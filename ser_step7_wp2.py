"""
CS-272 CEP - Speech Emotion Recognition on RAVDESS
Step 7: WP2 conflicting requirements - noise robustness, latency, model size.

Uses the repeat-0 models saved by steps 3-5 (6 speaker-independent folds).

Part A - noise robustness
    Every clip is corrupted with additive white Gaussian noise at SNR = 20, 10
    and 0 dB. The SNR is defined relative to the mean power of the trimmed
    speech segment, and the noise is spread over the whole 3 s window.
    Each model is evaluated on the noisy test actors of its fold (models are
    NOT retrained). Noisy features are cached in <out_dir>/cache/ so reruns are
    cheap. The clean condition is re-evaluated through the same code path and
    compared with the stored results as a consistency check.

Part B - latency and model size
    Single-clip (batch size 1) CPU inference on N random clips, measured from
    the loaded waveform: trimming + padding + feature extraction, then
    scaler/selector + classifier. Disk read time is excluded. Reported as
    median and inter-quartile range. Sizes are serialised sizes of everything
    needed at inference (WavLM backbone included).

Usage
    python ser_step7_wp2.py --out_dir ./outputs                 # everything
    python ser_step7_wp2.py --out_dir ./outputs --skip_wavlm    # skip the slow part
    python ser_step7_wp2.py --out_dir ./outputs --skip_noise    # latency/size only

    Before the first run, create the SVM (all feats) repeat-0 models:
    python ser_step3_classical.py --out_dir ./outputs --select none --models svm --repeats 1 --tag_suffix _models

Outputs
    results/noise_robustness_folds.csv, tables/table_noise.csv,
    tables/table_wp2_tradeoff.csv/.tex, figures/fig7_noise_robustness.png,
    figures/fig8_tradeoff.png, results/latency_env.json
"""
import argparse
import json
import os
import pickle
import platform
import time
import warnings
from pathlib import Path

import joblib
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

import ser_step2_features as s2
from ser_step5_wavlm import MODEL_NAME, TOP_DB, valid_frames
from ser_step5_wavlm import N_SAMPLES as N16
from ser_step5_wavlm import SR as SR16

SEED = 42
N22 = s2.N_SAMPLES

# (display name, kind, model-file template, csv prefix for the consistency check, raw model name)
SPECS = [
    ("NB (PCA)", "A", "trackA_aug1_selmi_all_nb_r0_f{f}.joblib", "trackA_aug1_selmi_all", "nb"),
    ("SVM (MI-200)", "A", "trackA_aug1_selmi_all_svm_r0_f{f}.joblib", "trackA_aug1_selmi_all", "svm"),
    ("SVM (all feats)", "A", "trackA_aug1_selnone_all_models_svm_r0_f{f}.joblib", "trackA_aug1_selnone_all", "svm"),
    ("RF", "A", "trackA_aug1_selmi_all_rf_r0_f{f}.joblib", "trackA_aug1_selmi_all", "rf"),
    ("XGBoost", "A", "trackA_aug1_selmi_all_xgb_r0_f{f}.joblib", "trackA_aug1_selmi_all", "xgb"),
    ("CNN-BiLSTM", "cnn", "trackB_cnn_r0_f{f}.pt", "trackB_cnn", "cnn_bilstm"),
    ("WavLM+LR", "wavlm", "wavlm_lr_r0_f{f}.joblib", "wavlm_lr", "wavlm_lr"),
]


class SlicedNB:
    """Compatibility class: step 3 pickled its Naive Bayes wrapper under __main__."""
    def predict(self, Z):
        return self.nb.predict(Z[:, :self.k])

    def predict_proba(self, Z):
        return self.nb.predict_proba(Z[:, :self.k])


# ----------------------------------------------------------------- utilities
def transform_A(b, X):
    X = X[:, b["cols"]]
    if b.get("scaler") is not None:
        X = b["scaler"].transform(X)
    if b.get("pca") is not None:
        X = b["pca"].transform(X)
    if b.get("selector") is not None:
        X = b["selector"].transform(X)
    return X


def wavlm_feats(E_mean, E_std, idx, layer):
    return np.concatenate([E_mean[idx, layer], E_std[idx, layer]], axis=1)


def met(y, p):
    return {"acc": accuracy_score(y, p), "uar": balanced_accuracy_score(y, p),
            "f1_macro": f1_score(y, p, average="macro", zero_division=0)}


def noisy_signal(y, snr_db, rng, n_total, region="window"):
    """Trimmed signal y (len <= n_total) -> zero-padded + AWGN.

    region="window": noise over the whole window, including the padded tail.
    region="speech": noise only on the speech segment (padding stays exactly
                     zero), matching the noise augmentation used in training.
    """
    p = np.mean(y ** 2) + 1e-12
    sigma = np.sqrt(p / 10 ** (snr_db / 10))
    if region == "speech":
        out = np.pad(y, (0, n_total - len(y))).astype(np.float64)
        out[:len(y)] += rng.normal(0.0, sigma, len(y))
        return out
    return np.pad(y, (0, n_total - len(y))) + rng.normal(0.0, sigma, n_total)


# --------------------------------------------------- noisy feature extraction
def noisy_AB(idx, path, snr, region):
    warnings.filterwarnings("ignore")
    y = s2.load_and_trim(path)[:N22]
    rng = np.random.default_rng([SEED, int(snr), int(idx)])
    yn = noisy_signal(y, snr, rng, N22, region).astype(np.float32)
    mat, _ = s2.frame_features(yn)
    return idx, s2.aggregate(mat), s2.log_mel(yn)


def region_suffix(region):
    return "" if region == "window" else "_speech"


def build_noisy_AB(df, snr, cache, n_jobs, region):
    sfx = region_suffix(region)
    fa, fb = cache / f"noisy_snr{snr}_trackA{sfx}.npy", cache / f"noisy_snr{snr}_trackB{sfx}.npy"
    if fa.exists() and fb.exists():
        return np.load(fa), np.load(fb)
    print(f"  extracting Track A/B features at {snr} dB ...", flush=True)
    res = Parallel(n_jobs=n_jobs, verbose=0)(delayed(noisy_AB)(i, p, snr, region) for i, p in zip(df.index, df.path))
    res.sort(key=lambda r: r[0])
    A = np.stack([r[1] for r in res]); B = np.stack([r[2] for r in res])
    np.save(fa, A); np.save(fb, B)
    return A, B


def load_wavlm(threads):
    import torch
    from transformers import AutoFeatureExtractor, WavLMModel
    if threads:
        torch.set_num_threads(threads)
    fe = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
    return WavLMModel.from_pretrained(MODEL_NAME).eval(), bool(fe.do_normalize)


def wavlm_pool(model, waves, n_valids):
    import torch
    with torch.no_grad():
        hs = model(torch.from_numpy(np.stack(waves).astype(np.float32)), output_hidden_states=True).hidden_states
    H = torch.stack(hs, dim=1)
    means, stds = [], []
    for i, nv in enumerate(n_valids):
        seg = H[i, :, :valid_frames(nv, H.shape[2])]
        means.append(seg.mean(1).numpy()); stds.append(seg.std(1, unbiased=False).numpy())
    return np.stack(means), np.stack(stds)


def build_noisy_wavlm(df, snr, cache, wl, region, bs=16):
    f = cache / f"noisy_snr{snr}_wavlm{region_suffix(region)}.npz"
    if f.exists():
        z = np.load(f); return z["mean"], z["std"]
    model, do_norm = wl
    print(f"  extracting WavLM embeddings at {snr} dB (slow) ...", flush=True)
    M, S = [], []
    for s in range(0, len(df), bs):
        waves, nvs = [], []
        for i in df.index[s:s + bs]:
            y, _ = librosa.load(df.path[i], sr=SR16, mono=True)
            y, _ = librosa.effects.trim(y, top_db=TOP_DB)
            y = y[:N16]; nvs.append(len(y))
            rng = np.random.default_rng([SEED, int(snr), int(i), 16])
            yn = noisy_signal(y, snr, rng, N16, region)
            if do_norm:
                yn = (yn - yn[:nvs[-1]].mean()) / np.sqrt(yn[:nvs[-1]].var() + 1e-7)
            waves.append(yn)
        m, sd = wavlm_pool(model, waves, nvs)
        M.append(m); S.append(sd)
        print(f"    {min(s + bs, len(df))}/{len(df)}", end="\r", flush=True)
    M, S = np.concatenate(M), np.concatenate(S)
    np.savez(f, mean=M, std=S)
    return M, S


# ------------------------------------------------------------------ Part A
def cnn_predict(ck, XB, idx):
    from ser_step4_cnn_bilstm import CNNBiLSTM, predict
    m = CNNBiLSTM(dropout=ck["hp"]["dropout"])
    m.load_state_dict(ck["state_dict"])
    return predict(m, XB[None], idx, ck["mean"], ck["std"]).argmax(1)


def evaluate_noise(df, folds, args, out, cache, specs):
    y = df.label.to_numpy()
    snrs = list(args.snrs)
    conds = ["clean"] + snrs
    use_AB = any(k in ("A", "cnn") for _, k, *_ in specs)
    use_W = any(k == "wavlm" for _, k, *_ in specs)

    featA, featB, featW = {}, {}, {}
    if use_AB:
        featA["clean"] = np.load(cache / "trackA.npz", allow_pickle=True)["X"][0]
        featB["clean"] = np.load(cache / "trackB.npz", allow_pickle=True)["X"][0]
        for snr in snrs:
            featA[snr], featB[snr] = build_noisy_AB(df, snr, cache, args.n_jobs, args.noise_region)
    if use_W:
        e = np.load(cache / "wavlm_embeddings.npz", allow_pickle=True)
        featW["clean"] = (e["mean"], e["std"])
        wl = load_wavlm(args.threads)
        for snr in snrs:
            featW[snr] = build_noisy_wavlm(df, snr, cache, wl, args.noise_region)

    rows = []
    for name, kind, tmpl, _, _ in specs:
        for f in range(6):
            path = out / "models" / tmpl.format(f=f)
            te = df.index[df.actor.isin(folds["repeat_0"][f]["test_actors"])].to_numpy()
            if kind == "A":
                b = joblib.load(path)
            elif kind == "cnn":
                import torch
                ck = torch.load(path, weights_only=False)
            else:
                b = joblib.load(path)
            for c in conds:
                if kind == "A":
                    p = b["model"].predict(transform_A(b, featA[c][te]))
                elif kind == "cnn":
                    p = cnn_predict(ck, featB[c], te)
                else:
                    Z = b["scaler"].transform(wavlm_feats(*featW[c], te, b["layer"]))
                    p = b["model"].predict(Z)
                rows.append({"model": name, "condition": c, "fold": f, **met(y[te], p)})
        print(f"  evaluated {name}", flush=True)
    return pd.DataFrame(rows)


def consistency_check(clean_df, res_dir, specs):
    print("\nConsistency check (clean macro-F1 re-evaluated vs stored fold results):")
    for name, _, _, prefix, raw in specs:
        f = res_dir / f"{prefix}_folds.csv"
        if not f.exists():
            continue
        ref = pd.read_csv(f)
        ref = ref[(ref.model == raw) & (ref.repeat == 0)].set_index("fold").f1_macro
        mine = clean_df[clean_df.model == name].set_index("fold").f1_macro
        diff = (mine - ref).abs().max()
        print(f"  {name:<16} max |dF1| = {diff:.4f}" + ("" if diff < 1e-3 else "   <-- MISMATCH, investigate"))


# ------------------------------------------------------------------ Part B
def param_info(kind, name, b):
    if kind == "A":
        m, d = b["model"], 576
        if name.startswith("NB"):
            n = (2 * d + b["pca"].components_.size + b["pca"].mean_.size + b["pca"].explained_variance_.size
                 + m.nb.theta_.size + m.nb.var_.size)
            return n, "parameters"
        if name.startswith("SVM"):
            return m.support_vectors_.size + m.dual_coef_.size + m.intercept_.size + 2 * d, "parameters"
        if name == "RF":
            return int(sum(e.tree_.node_count for e in m.estimators_)), "tree nodes"
        return int(m.get_booster().trees_to_dataframe().shape[0]), "tree nodes"
    return None, None


def measure_latency(df, specs, args, out):
    torch = None
    if any(k in ("cnn", "wavlm") for _, k, *_ in specs):
        import torch
        if args.threads:
            torch.set_num_threads(args.threads)
    rng = np.random.default_rng(SEED)
    ids = rng.choice(df.index.to_numpy(), size=args.n_latency + 5, replace=False)
    warm = 5

    bundles, cnn_ck, wl = {}, None, None
    for name, kind, tmpl, _, _ in specs:
        p = out / "models" / tmpl.format(f=0)
        if kind == "cnn":
            from ser_step4_cnn_bilstm import CNNBiLSTM
            cnn_ck = torch.load(p, weights_only=False)
            net = CNNBiLSTM(dropout=cnn_ck["hp"]["dropout"]); net.load_state_dict(cnn_ck["state_dict"]); net.eval()
            bundles[name] = net
        else:
            b = joblib.load(p)
            if name in ("RF", "XGBoost"):         # single-thread inference for batch-1 deployment
                if name == "RF":
                    b["model"].n_jobs = 1
                else:
                    b["model"].set_params(n_jobs=1); b["model"].get_booster().set_param({"nthread": 1})
            bundles[name] = b
    if any(k == "wavlm" for _, k, *_ in specs):
        wl = load_wavlm(args.threads)

    t_feat = {"A": [], "cnn": [], "wavlm": []}
    t_inf = {n: [] for n, *_ in specs}
    for c, i in enumerate(ids):
        path = df.path[i]
        y22, _ = librosa.load(path, sr=s2.SR, mono=True)
        y16, _ = librosa.load(path, sr=SR16, mono=True)
        # Track A features (shared by all classical models)
        t0 = time.perf_counter()
        y = s2.pad_truncate(librosa.effects.trim(y22, top_db=s2.TOP_DB)[0]).astype(np.float32)
        a = s2.aggregate(s2.frame_features(y)[0])
        ta = time.perf_counter() - t0
        row = {}
        for name, kind, *_ in specs:
            if kind == "A":
                b = bundles[name]
                t0 = time.perf_counter()
                b["model"].predict(transform_A(b, a[None]))
                row[name] = time.perf_counter() - t0
        if any(k == "cnn" for _, k, *_ in specs):
            t0 = time.perf_counter()
            yb = s2.pad_truncate(librosa.effects.trim(y22, top_db=s2.TOP_DB)[0]).astype(np.float32)
            lm = s2.log_mel(yb)
            tcf = time.perf_counter() - t0
            t0 = time.perf_counter()
            x = ((lm.astype(np.float32) - cnn_ck["mean"][:, None]) / cnn_ck["std"][:, None])
            with torch.no_grad():
                bundles["CNN-BiLSTM"](torch.from_numpy(x)[None, None]).argmax(1)
            row["CNN-BiLSTM"] = time.perf_counter() - t0
        if wl is not None:
            model, do_norm = wl
            t0 = time.perf_counter()
            yw = librosa.effects.trim(y16, top_db=TOP_DB)[0][:N16]
            nv = len(yw)
            if do_norm:
                yw = (yw - yw.mean()) / np.sqrt(yw.var() + 1e-7)
            yw = np.pad(yw, (0, N16 - nv))
            m_, s_ = wavlm_pool(model, [yw], [nv])
            twf = time.perf_counter() - t0
            b = bundles["WavLM+LR"]
            t0 = time.perf_counter()
            Z = b["scaler"].transform(np.concatenate([m_[:, b["layer"]], s_[:, b["layer"]]], 1))
            b["model"].predict(Z)
            row["WavLM+LR"] = time.perf_counter() - t0
        if c >= warm:
            t_feat["A"].append(ta)
            if any(k == "cnn" for _, k, *_ in specs):
                t_feat["cnn"].append(tcf)
            if wl is not None:
                t_feat["wavlm"].append(twf)
            for k, v in row.items():
                t_inf[k].append(v)
        if (c + 1) % 20 == 0:
            print(f"  latency clips {c + 1}/{len(ids)}", flush=True)

    env = {"platform": platform.platform(), "processor": platform.processor(),
           "cpu_count": os.cpu_count(),
           "torch_threads": torch.get_num_threads() if torch else None,
           "n_clips": args.n_latency, "batch_size": 1}
    json.dump(env, open(out / "results" / "latency_env.json", "w"), indent=2)

    rows = []
    for name, kind, *_ in specs:
        fe = np.array(t_feat[kind]) * 1000
        inf = np.array(t_inf[name]) * 1000
        tot = fe + inf
        b = bundles[name]
        if kind == "cnn":
            n_par, unit = cnn_ck["n_params"], "parameters"
            size = n_par * 4 / 1e6
        elif kind == "wavlm":
            n_par, unit = 94381936 + b["model"].coef_.size + b["model"].intercept_.size + 2 * 1536, "parameters"
            size = 94381936 * 4 / 1e6 + len(pickle.dumps(b, protocol=4)) / 1e6
        else:
            n_par, unit = param_info("A", name, b)
            size = len(pickle.dumps(b, protocol=4)) / 1e6
        rows.append({"model": name, "feature_ms": np.median(fe), "inference_ms": np.median(inf),
                     "total_ms_median": np.median(tot), "total_ms_q1": np.percentile(tot, 25),
                     "total_ms_q3": np.percentile(tot, 75), "size_MB": size,
                     "n_params_or_nodes": n_par, "unit": unit})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- main
def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="./outputs")
    ap.add_argument("--snrs", type=int, nargs="+", default=[20, 10, 0])
    ap.add_argument("--n_latency", type=int, default=100)
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    ap.add_argument("--n_jobs", type=int, default=-1)
    ap.add_argument("--noise_region", choices=["window", "speech"], default="window",
                    help="window: noise over the whole 3 s window (primary); "
                         "speech: noise on the speech segment only (control, matches training augmentation)")
    ap.add_argument("--skip_noise", action="store_true")
    ap.add_argument("--skip_latency", action="store_true")
    ap.add_argument("--skip_wavlm", action="store_true")
    ap.add_argument("--skip_cnn", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir)
    res_dir, tab, fig, cache = out / "results", out / "tables", out / "figures", out / "cache"
    for d in (tab, fig):
        d.mkdir(exist_ok=True)
    df = pd.read_csv(out / "metadata.csv")
    folds = json.load(open(out / "folds.json"))

    specs = []
    for sp in SPECS:
        if (sp[1] == "wavlm" and args.skip_wavlm) or (sp[1] == "cnn" and args.skip_cnn):
            continue
        if not all((out / "models" / sp[2].format(f=f)).exists() for f in range(6)):
            print(f"[skip] {sp[0]}: model files not found in {out / 'models'}")
            continue
        specs.append(sp)
    print("Models used:", [s[0] for s in specs])

    # ---------------- Part A
    noise_df = None
    if not args.skip_noise:
        print(f"\n=== Part A: noise robustness (noise region: {args.noise_region}) ===")
        noise_df = evaluate_noise(df, folds, args, out, cache, specs)
        sfx = region_suffix(args.noise_region)
        noise_df.to_csv(res_dir / f"noise_robustness_folds{sfx}.csv", index=False)
        consistency_check(noise_df[noise_df.condition == "clean"], res_dir, specs)

        conds = ["clean"] + list(args.snrs)
        label = lambda c: "Clean" if c == "clean" else f"{c} dB"
        rows = []
        for name, *_ in specs:
            d = noise_df[noise_df.model == name]
            r = {"Model": name}
            for c in conds:
                s = d[d.condition == c]
                r[f"F1 {label(c)}"] = f"{s.f1_macro.mean():.3f} ± {s.f1_macro.std(ddof=1):.3f}"
            for c in conds:
                s = d[d.condition == c]
                r[f"UAR {label(c)}"] = f"{s.uar.mean():.3f}"
            f_clean = d[d.condition == "clean"].f1_macro.mean()
            f_low = d[d.condition == min(args.snrs)].f1_macro.mean()
            r[f"F1 retained @{min(args.snrs)} dB"] = f"{100 * f_low / f_clean:.0f}%"
            rows.append(r)
        nt = pd.DataFrame(rows)
        nt.to_csv(tab / f"table_noise{sfx}.csv", index=False)
        print("\n", nt.to_string(index=False))

        f7, axs = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
        for ax, (col, lab) in zip(axs, (("uar", "UAR"), ("f1_macro", "Macro-F1"))):
            for name, *_ in specs:
                d = noise_df[noise_df.model == name]
                m = [d[d.condition == c][col].mean() for c in conds]
                sd = [d[d.condition == c][col].std(ddof=1) for c in conds]
                ax.errorbar(range(len(conds)), m, yerr=sd, marker="o", ms=3, capsize=2, lw=1, label=name)
            ax.axhline(1 / 8, color="k", ls=":", lw=0.8)
            ax.set_xticks(range(len(conds))); ax.set_xticklabels([label(c) for c in conds])
            ax.set_xlabel("Test condition (SNR)"); ax.set_ylabel(lab)
            ax.set_ylim(0.0, 0.9); ax.grid(alpha=0.3)
        h, l = axs[0].get_legend_handles_labels()
        f7.legend(h, l, loc="lower center", ncol=4, fontsize=6, bbox_to_anchor=(0.5, -0.14))
        f7.savefig(fig / f"fig7_noise_robustness{sfx}.png", dpi=300, bbox_inches="tight")

    # ---------------- Part B
    if not args.skip_latency:
        print("\n=== Part B: latency and model size ===")
        lat = measure_latency(df, specs, args, out)
        nf = res_dir / "noise_robustness_folds.csv"
        trade_noise = noise_df if (noise_df is not None and args.noise_region == "window") else (
            pd.read_csv(nf) if nf.exists() else None)
        if trade_noise is not None:
            nd = trade_noise.copy(); nd["condition"] = nd.condition.astype(str)
            for c in ["clean"] + [str(s_) for s_ in args.snrs]:
                lat[f"F1 {c}"] = lat.model.map(nd[nd.condition == c].groupby("model").f1_macro.mean())
            lat["UAR clean"] = lat.model.map(nd[nd.condition == "clean"].groupby("model").uar.mean())
        lat.to_csv(tab / "table_wp2_tradeoff.csv", index=False)
        show = lat.copy()
        for c in ("feature_ms", "inference_ms", "total_ms_median", "total_ms_q1", "total_ms_q3", "size_MB"):
            show[c] = show[c].map(lambda v: f"{v:.2f}" if v < 10 else f"{v:.0f}")
        show["n_params_or_nodes"] = show.apply(lambda r: f"{int(r.n_params_or_nodes):,} {r.unit}", axis=1)
        print("\n", show.drop(columns="unit").to_string(index=False))

        if "UAR clean" in lat:
            f8, axs = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
            for ax, (xcol, xl) in zip(axs, (("total_ms_median", "Median latency per clip (ms, log scale)"),
                                           ("size_MB", "Inference model size (MB, log scale)"))):
                ax.scatter(lat[xcol], lat["UAR clean"], s=18)
                for _, r in lat.iterrows():
                    ax.annotate(r.model, (r[xcol], r["UAR clean"]), fontsize=5.5,
                                xytext=(3, 3), textcoords="offset points")
                ax.set_xscale("log"); ax.set_xlabel(xl); ax.set_ylim(0.3, 0.9); ax.grid(alpha=0.3)
            axs[0].set_ylabel("Clean UAR (6 folds)")
            f8.savefig(fig / "fig8_tradeoff.png", dpi=300, bbox_inches="tight")
    print(f"\nTables -> {tab}\nFigures -> {fig}")


if __name__ == "__main__":
    main()
