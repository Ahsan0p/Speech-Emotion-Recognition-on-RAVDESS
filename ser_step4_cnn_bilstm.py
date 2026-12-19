"""
CS-272 CEP - Speech Emotion Recognition on RAVDESS
Step 4: 2D-CNN + BiLSTM on Track B (log-Mel spectrograms), CPU friendly.

Architecture (~190k parameters)
    3 x [Conv2d 3x3 -> BatchNorm -> ReLU -> MaxPool]   (channels 16, 32, 64)
    -> frames as a sequence (T'=16, 64 channels x 8 mel groups = 512)
    -> Linear(512,128) -> BiLSTM(64 per direction)
    -> [mean-pool ; max-pool] over time -> Dropout -> Linear(256, 8)

Protocol (same folds as the classical models)
    * Train actors: in every epoch each clip is drawn from the original or from
      one randomly chosen cached augmentation (see step 2). Validation and test
      actors always use the original clips -> no augmentation leakage.
    * Per-mel-bin mean/std normalisation is fitted on training actors only.
    * Early stopping and learning-rate scheduling use macro-F1 on the 4
      validation actors. The best-epoch weights are then evaluated ONCE on the
      4 test actors.
    * Fixed hyperparameters (no grid search, see HP below). Note: unlike the
      classical models the network is not refitted on train+val actors.

Usage
    python ser_step4_cnn_bilstm.py --out_dir ./outputs --repeats 1 --max_folds 1   # smoke test
    python ser_step4_cnn_bilstm.py --out_dir ./outputs                             # 6 folds (repeat 0)
    python ser_step4_cnn_bilstm.py --out_dir ./outputs --repeats 3                 # 18 folds (slow)

Outputs
    results/trackB_cnn_folds.csv, trackB_cnn_preds.pkl, trackB_cnn_history.json
    models/trackB_cnn_r0_f<k>.pt   (weights + normalisation statistics)
"""
import argparse
import copy
import json
import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, roc_auc_score)

SEED = 42
N_CLASSES = 8
HP = dict(batch_size=32, lr=1e-3, weight_decay=1e-4, max_epochs=60, patience=10,
          dropout=0.3, label_smoothing=0.05, freq_mask=15, time_mask=20)


# ------------------------------------------------------------------------ model
class CNNBiLSTM(nn.Module):
    def __init__(self, n_mels=128, n_classes=N_CLASSES, dropout=0.3):
        super().__init__()

        def block(cin, cout, pool):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout),
                                 nn.ReLU(inplace=True), nn.MaxPool2d(pool))

        self.cnn = nn.Sequential(block(1, 16, (2, 2)), block(16, 32, (2, 2)), block(32, 64, (4, 2)))
        feat = 64 * (n_mels // 16)
        self.proj = nn.Sequential(nn.Linear(feat, 128), nn.ReLU(inplace=True), nn.Dropout(dropout))
        self.lstm = nn.LSTM(128, 64, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(256, n_classes)

    def forward(self, x):                      # x: (B, 1, n_mels, T)
        h = self.cnn(x)                        # (B, 64, n_mels/16, T/8)
        B, C, Fq, T = h.shape
        h = h.permute(0, 3, 1, 2).reshape(B, T, C * Fq)
        h = self.proj(h)
        h, _ = self.lstm(h)                    # (B, T, 128)
        h = torch.cat([h.mean(1), h.max(1).values], dim=1)
        return self.fc(self.drop(h))


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# ------------------------------------------------------------------------- data
def spec_augment(x, f_max, t_max, rng):
    """Random frequency/time masking on a normalised batch (B,1,F,T), in place."""
    B, _, Fq, T = x.shape
    for i in range(B):
        fw = int(rng.integers(0, f_max + 1)); f0 = int(rng.integers(0, Fq - fw + 1))
        tw = int(rng.integers(0, t_max + 1)); t0 = int(rng.integers(0, T - tw + 1))
        x[i, :, f0:f0 + fw, :] = 0.0
        x[i, :, :, t0:t0 + tw] = 0.0
    return x


def make_batch(XB, var_idx, clip_idx, mean, std):
    arr = np.stack([XB[v, c] for v, c in zip(var_idx, clip_idx)]).astype(np.float32)
    arr = (arr - mean[None, :, None]) / std[None, :, None]
    return torch.from_numpy(arr).unsqueeze(1)


@torch.no_grad()
def predict(model, XB, clip_idx, mean, std, bs=128):
    model.eval()
    probs = []
    for i in range(0, len(clip_idx), bs):
        c = clip_idx[i:i + bs]
        x = make_batch(XB, np.zeros(len(c), dtype=int), c, mean, std)
        probs.append(F.softmax(model(x), dim=1).numpy())
    return np.concatenate(probs)


def metrics(y, probs):
    pred = probs.argmax(1)
    aucs = [roc_auc_score(y == c, probs[:, c]) for c in range(N_CLASSES) if (y == c).any()]
    return {"acc": accuracy_score(y, pred), "uar": balanced_accuracy_score(y, pred),
            "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
            "prec_macro": precision_score(y, pred, average="macro", zero_division=0),
            "auc_macro": float(np.mean(aucs))}


# ---------------------------------------------------------------------- training
def run_fold(df, XB, folds, r, f, args, out):
    fd = folds[f"repeat_{r}"][f]
    labels = df.label.to_numpy()
    tr = df.index[df.actor.isin(fd["train_actors"])].to_numpy()
    va = df.index[df.actor.isin(fd["val_actors"])].to_numpy()
    te = df.index[df.actor.isin(fd["test_actors"])].to_numpy()
    n_var = XB.shape[0] if args.aug else 1

    # normalisation statistics from the original training clips only
    tr_orig = XB[0, tr].astype(np.float32)
    mean, std = tr_orig.mean(axis=(0, 2)), tr_orig.std(axis=(0, 2)) + 1e-6

    seed = SEED + 100 * r + f
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = CNNBiLSTM(dropout=HP["dropout"])
    opt = torch.optim.Adam(model.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=4)
    counts = np.bincount(labels[tr], minlength=N_CLASSES).astype(np.float32)
    cw = torch.tensor(counts.sum() / (N_CLASSES * np.maximum(counts, 1)))
    loss_fn = nn.CrossEntropyLoss(weight=cw, label_smoothing=HP["label_smoothing"])

    best_f1, best_state, best_epoch, bad = -1.0, None, 0, 0
    history = []
    t0 = time.time()
    for epoch in range(1, HP["max_epochs"] + 1):
        model.train()
        order = rng.permutation(tr)
        variants = rng.integers(0, n_var, size=len(order))   # 0 = original
        run_loss = 0.0
        for i in range(0, len(order), HP["batch_size"]):
            c, v = order[i:i + HP["batch_size"]], variants[i:i + HP["batch_size"]]
            if len(c) < 2:
                continue
            x = make_batch(XB, v, c, mean, std)
            if args.specaug:
                x = spec_augment(x, HP["freq_mask"], HP["time_mask"], rng)
            y = torch.from_numpy(labels[c]).long()
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            run_loss += loss.item() * len(c)
        val_probs = predict(model, XB, va, mean, std)
        val_f1 = f1_score(labels[va], val_probs.argmax(1), average="macro", zero_division=0)
        sched.step(val_f1)
        history.append({"epoch": epoch, "train_loss": run_loss / len(order), "val_f1": float(val_f1)})
        if val_f1 > best_f1:
            best_f1, best_epoch, bad = val_f1, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= HP["patience"]:
                break
    train_time = time.time() - t0

    model.load_state_dict(best_state)
    probs = predict(model, XB, te, mean, std)
    m = metrics(labels[te], probs)
    if r == 0 and args.save_models:
        torch.save({"state_dict": best_state, "mean": mean, "std": std, "hp": HP,
                    "n_params": n_params(model)},
                   Path(args.out_dir) / "models" / f"trackB_cnn_r0_f{f}.pt")
    out["rows"].append({"model": "cnn_bilstm", "repeat": r, "fold": f,
                        "test_actors": str(fd["test_actors"]), "params": json.dumps(HP),
                        "val_f1": best_f1, "best_epoch": best_epoch, "epochs_run": len(history),
                        "n_params": n_params(model), "train_time_s": train_time, **m})
    out["preds"][f"cnn_bilstm|r{r}|f{f}"] = {"idx": te, "y_true": labels[te],
                                            "y_pred": probs.argmax(1), "scores": probs}
    out["hist"][f"r{r}_f{f}"] = history
    print(f"  r{r} f{f}: UAR={m['uar']:.3f} F1={m['f1_macro']:.3f} acc={m['acc']:.3f} "
          f"(best epoch {best_epoch}/{len(history)}, val F1={best_f1:.3f}, {train_time:.0f}s)", flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="./outputs")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--max_folds", type=int, default=None)
    ap.add_argument("--aug", type=int, default=1, help="1 = draw cached augmented variants in training")
    ap.add_argument("--specaug", type=int, default=1, help="1 = frequency/time masking")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: all)")
    ap.add_argument("--save_models", type=int, default=1)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    tag = f"aug{args.aug}_spec{args.specaug}"
    suffix = "" if (args.aug and args.specaug) else f"_{tag}"

    out_dir = Path(args.out_dir)
    (out_dir / "results").mkdir(parents=True, exist_ok=True)
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(out_dir / "metadata.csv")
    folds = json.load(open(out_dir / "folds.json"))
    XB = np.load(out_dir / "cache" / "trackB.npz", allow_pickle=True)["X"]   # (variants, clips, mel, T)
    print(f"Track B {XB.shape} | threads={torch.get_num_threads()} | "
          f"parameters={n_params(CNNBiLSTM()):,} | {tag}")

    out = {"rows": [], "preds": {}, "hist": {}}
    t_start = time.time()
    for r in range(args.repeats):
        n_f = len(folds[f"repeat_{r}"])
        for f in range(min(n_f, args.max_folds or n_f)):
            run_fold(df, XB, folds, r, f, args, out)

    res = pd.DataFrame(out["rows"])
    res.to_csv(out_dir / "results" / f"trackB_cnn{suffix}_folds.csv", index=False)
    with open(out_dir / "results" / f"trackB_cnn{suffix}_preds.pkl", "wb") as fh:
        pickle.dump(out["preds"], fh)
    with open(out_dir / "results" / f"trackB_cnn{suffix}_history.json", "w") as fh:
        json.dump(out["hist"], fh)

    print("\n=== Mean +/- std over folds ===")
    print(res[["acc", "uar", "f1_macro", "prec_macro", "auc_macro", "train_time_s"]]
          .agg(["mean", "std"]).round(3).to_string())
    print(f"\nTotal time: {(time.time() - t_start) / 60:.1f} min")
