"""
CS-272 CEP - Speech Emotion Recognition on RAVDESS
Step 5: frozen WavLM embeddings + simple classifier head.

Stage 1 (--stage extract), run once (CPU, several minutes):
    load audio at 16 kHz mono -> trim (top_db=25) -> (optional) per-utterance
    normalisation as required by the model's feature-extractor config -> pad to
    3.0 s -> frozen microsoft/wavlm-base-plus -> hidden states of all 13 layers
    -> mean and standard-deviation pooling over the VALID frames only
    (zero padding is excluded from pooling).
    Saved to <out_dir>/cache/wavlm_embeddings.npz

Stage 2 (--stage head): same protocol as the other models
    For every repeat/fold (speaker-independent, same folds as steps 3 and 4):
      1. For each of the 13 layers, fit StandardScaler + LogisticRegression
         (C=0.1, balanced class weights) on the 16 training actors and score
         macro-F1 on the 4 validation actors.
      2. The layer with the best validation F1 is selected; C in {0.01, 0.1, 1}
         is then tuned on the validation actors for that layer.
      3. The selected configuration is refitted on train + validation actors
         and evaluated once on the 4 test actors.
    Per-layer validation F1 and per-layer test UAR are also saved. The per-layer
    TEST scores are for analysis (layer-wise plot) only and are never used for
    selection.

Usage
    pip install transformers
    python ser_step5_wavlm.py --out_dir ./outputs --stage extract --limit 16   # smoke test
    python ser_step5_wavlm.py --out_dir ./outputs --stage extract              # full
    python ser_step5_wavlm.py --out_dir ./outputs --stage head

Outputs (stage 2), in <out_dir>/results/:
    wavlm_lr_folds.csv, wavlm_lr_preds.pkl, wavlm_lr_layerwise.csv
    <out_dir>/models/wavlm_lr_r0_f<k>.joblib (repeat 0 heads)
"""
import argparse
import json
import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_CLASSES = 8
MODEL_NAME = "microsoft/wavlm-base-plus"
SR = 16000
N_SAMPLES = int(3.0 * SR)
TOP_DB = 25
HOP_SAMPLES, RF_SAMPLES = 320, 400   # WavLM conv front-end: total stride and receptive field


# ------------------------------------------------------------------- stage 1
def valid_frames(n_valid, n_total_frames):
    vf = (n_valid - RF_SAMPLES) // HOP_SAMPLES + 1
    return int(min(max(vf, 1), n_total_frames))


def extract(args):
    import librosa
    import torch
    from transformers import AutoFeatureExtractor, WavLMModel

    out = Path(args.out_dir)
    df = pd.read_csv(out / "metadata.csv")
    if args.limit:
        df = df.iloc[:args.limit]
    if args.threads:
        torch.set_num_threads(args.threads)

    fe = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
    model = WavLMModel.from_pretrained(MODEL_NAME).eval()
    n_params = sum(p.numel() for p in model.parameters())
    n_layers, dim = model.config.num_hidden_layers + 1, model.config.hidden_size
    print(f"{MODEL_NAME}: {n_params:,} parameters | layers={n_layers} dim={dim} | "
          f"do_normalize={fe.do_normalize} | threads={torch.get_num_threads()}")

    N = len(df)
    means = np.zeros((N, n_layers, dim), np.float32)
    stds = np.zeros((N, n_layers, dim), np.float32)
    t_model = 0.0
    for s in range(0, N, args.batch_size):
        batch, vfr = [], []
        for p in df.path.iloc[s:s + args.batch_size]:
            y, _ = librosa.load(p, sr=SR, mono=True)
            y, _ = librosa.effects.trim(y, top_db=TOP_DB)
            y = y[:N_SAMPLES]
            n_valid = len(y)
            if fe.do_normalize:
                y = (y - y.mean()) / np.sqrt(y.var() + 1e-7)
            y = np.pad(y, (0, N_SAMPLES - n_valid))
            batch.append(y.astype(np.float32))
            vfr.append(n_valid)
        x = torch.from_numpy(np.stack(batch))
        t0 = time.time()
        with torch.no_grad():
            hs = model(x, output_hidden_states=True).hidden_states
        t_model += time.time() - t0
        H = torch.stack(hs, dim=1)                       # (B, L, T, D)
        for i, nv in enumerate(vfr):
            seg = H[i, :, :valid_frames(nv, H.shape[2])]
            means[s + i] = seg.mean(1).numpy()
            stds[s + i] = seg.std(1, unbiased=False).numpy()
        print(f"  {min(s + args.batch_size, N)}/{N} clips", flush=True)

    ms_per_clip = 1000 * t_model / N
    suffix = "_smoke" if args.limit else ""
    np.savez(out / "cache" / f"wavlm_embeddings{suffix}.npz", mean=means, std=stds,
             n_params=n_params, ms_per_clip_batched=ms_per_clip, model=MODEL_NAME)
    print(f"Saved embeddings {means.shape}. WavLM forward time: {ms_per_clip:.1f} ms/clip "
          f"(batch size {args.batch_size}, CPU)")


# ------------------------------------------------------------------- stage 2
def compute_metrics(y, probs):
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                                 precision_score, roc_auc_score)
    pred = probs.argmax(1)
    aucs = [roc_auc_score(y == c, probs[:, c]) for c in range(N_CLASSES) if (y == c).any()]
    return {"acc": accuracy_score(y, pred), "uar": balanced_accuracy_score(y, pred),
            "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
            "prec_macro": precision_score(y, pred, average="macro", zero_division=0),
            "auc_macro": float(np.mean(aucs))}


def head(args):
    from joblib import dump
    from scipy.stats import wilcoxon  # noqa: F401  (kept for later reuse)
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, f1_score
    from sklearn.preprocessing import StandardScaler

    out = Path(args.out_dir)
    (out / "results").mkdir(exist_ok=True)
    (out / "models").mkdir(exist_ok=True)
    df = pd.read_csv(out / "metadata.csv")
    folds = json.load(open(out / "folds.json"))
    emb = np.load(out / "cache" / "wavlm_embeddings.npz", allow_pickle=True)
    E = np.concatenate([emb["mean"], emb["std"]], axis=2)       # (clips, layers, 2*dim)
    n_layers = E.shape[1]
    labels = df.label.to_numpy()
    print(f"Embeddings {E.shape} | layers={n_layers}")

    def fit_lr(C, X, y):
        sc = StandardScaler().fit(X)
        lr = LogisticRegression(C=C, max_iter=1000, class_weight="balanced",
                                random_state=SEED).fit(sc.transform(X), y)
        return sc, lr

    rows, preds, layer_rows = [], {}, []
    t_start = time.time()
    for r in range(args.repeats):
        n_f = len(folds[f"repeat_{r}"])
        for f in range(min(n_f, args.max_folds or n_f)):
            fd = folds[f"repeat_{r}"][f]
            tr = df.index[df.actor.isin(fd["train_actors"])].to_numpy()
            va = df.index[df.actor.isin(fd["val_actors"])].to_numpy()
            te = df.index[df.actor.isin(fd["test_actors"])].to_numpy()
            fu = np.concatenate([tr, va])
            t0 = time.time()

            val_f1, test_uar = [], []
            for l in range(n_layers):
                sc, lr = fit_lr(0.1, E[tr, l], labels[tr])
                val_f1.append(f1_score(labels[va], lr.predict(sc.transform(E[va, l])),
                                       average="macro", zero_division=0))
                test_uar.append(balanced_accuracy_score(
                    labels[te], lr.predict(sc.transform(E[te, l]))))   # analysis only
                layer_rows.append({"repeat": r, "fold": f, "layer": l,
                                   "val_f1": val_f1[-1], "test_uar": test_uar[-1]})
            best_l = int(np.argmax(val_f1))

            c_scores = {}
            for C in (0.01, 0.1, 1.0):
                sc, lr = fit_lr(C, E[tr, best_l], labels[tr])
                c_scores[C] = f1_score(labels[va], lr.predict(sc.transform(E[va, best_l])),
                                       average="macro", zero_division=0)
            best_C = max(c_scores, key=c_scores.get)

            sc, lr = fit_lr(best_C, E[fu, best_l], labels[fu])
            probs = lr.predict_proba(sc.transform(E[te, best_l]))
            m = compute_metrics(labels[te], probs)
            elapsed = time.time() - t0
            rows.append({"model": "wavlm_lr", "repeat": r, "fold": f,
                         "test_actors": str(fd["test_actors"]),
                         "params": json.dumps({"layer": best_l, "C": best_C}),
                         "val_f1": c_scores[best_C], "n_train": len(fu),
                         "n_features": E.shape[2], "train_time_s": elapsed, **m})
            preds[f"wavlm_lr|r{r}|f{f}"] = {"idx": te, "y_true": labels[te],
                                            "y_pred": probs.argmax(1), "scores": probs}
            if r == 0:
                dump({"layer": best_l, "scaler": sc, "model": lr, "C": best_C},
                     out / "models" / f"wavlm_lr_r0_f{f}.joblib", compress=3)
            print(f"  r{r} f{f}: UAR={m['uar']:.3f} F1={m['f1_macro']:.3f} acc={m['acc']:.3f} "
                  f"layer={best_l} C={best_C} ({elapsed:.0f}s)", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(out / "results" / "wavlm_lr_folds.csv", index=False)
    pd.DataFrame(layer_rows).to_csv(out / "results" / "wavlm_lr_layerwise.csv", index=False)
    with open(out / "results" / "wavlm_lr_preds.pkl", "wb") as fh:
        pickle.dump(preds, fh)
    print("\n=== Mean +/- std over folds ===")
    print(res[["acc", "uar", "f1_macro", "prec_macro", "auc_macro", "train_time_s"]]
          .agg(["mean", "std"]).round(3).to_string())
    lw = pd.DataFrame(layer_rows).groupby("layer")[["val_f1", "test_uar"]].mean().round(3)
    print("\nLayer-wise mean (val macro-F1 used for selection; test UAR analysis only):")
    print(lw.to_string())
    print(f"\nTotal time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="./outputs")
    ap.add_argument("--stage", required=True, choices=["extract", "head"])
    ap.add_argument("--limit", type=int, default=None, help="extract: first N clips only (smoke test)")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max_folds", type=int, default=None)
    args = ap.parse_args()
    np.random.seed(SEED)
    (Path(args.out_dir) / "cache").mkdir(parents=True, exist_ok=True)
    extract(args) if args.stage == "extract" else head(args)
