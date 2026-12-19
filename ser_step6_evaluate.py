"""
CS-272 CEP - Speech Emotion Recognition on RAVDESS
Step 6: unified evaluation, statistical tests and figures.

Reads the result files written by steps 3-5 (in <out_dir>/results/) and writes
tables (<out_dir>/tables/) and figures (<out_dir>/figures/).

Usage
    pip install matplotlib
    python ser_step6_evaluate.py --out_dir ./outputs

What it produces
    Tables  : table1_overall (all folds), table2_repeat0 (same 6 folds for all
              models incl. the CNN), per-class recall, top confusions,
              Wilcoxon / paired t-test, McNemar (exact), actor-level bootstrap
              confidence intervals, ablations, feature-family importance.
    Figures : confusion matrices (identical colour scale), macro ROC curves
              (identical axes), fold-wise macro-F1 box plots, WavLM layer-wise
              curve, ablation bars (shared y axis), feature-family importance.

Statistical notes (also state these in the paper)
    * The 18 folds come from 3 repeats over the same 24 actors, so they are not
      fully independent; Wilcoxon / t-test p-values are somewhat optimistic.
    * Each repeat predicts every clip exactly once, so McNemar's exact test is
      run on the pooled out-of-fold predictions of one repeat at a time.
    * With 6 paired folds (CNN comparisons) the smallest attainable two-sided
      Wilcoxon p-value is 0.03125, which cannot survive Holm correction.
    * Bootstrap resamples whole ACTORS (cluster bootstrap), 10,000 resamples,
      percentile 95% intervals, repeat 0 predictions.
"""
import argparse
import itertools
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, ttest_rel, wilcoxon
from sklearn.metrics import roc_curve

SEED = 42
N_CLASSES = 8
N_BOOT = 10000
EMO = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
SHORT = ["neu", "calm", "hap", "sad", "ang", "fear", "disg", "surp"]

MAIN_SOURCES = [
    ("trackA_aug1_selmi_all", {"nb": "NB (PCA)", "svm": "SVM (MI-200)", "rf": "RF", "xgb": "XGBoost"}),
    ("trackA_aug1_selnone_all", {"svm": "SVM (all feats)"}),
    ("trackB_cnn", {"cnn_bilstm": "CNN-BiLSTM"}),
    ("wavlm_lr", {"wavlm_lr": "WavLM+LR"}),
]
ORDER = ["NB (PCA)", "SVM (MI-200)", "SVM (all feats)", "RF", "XGBoost", "CNN-BiLSTM", "WavLM+LR"]
W18 = ["NB (PCA)", "SVM (MI-200)", "SVM (all feats)", "RF", "XGBoost", "WavLM+LR"]
METRICS = ["acc", "uar", "f1_macro", "prec_macro", "auc_macro"]
METRIC_LABEL = {"acc": "Accuracy", "uar": "UAR", "f1_macro": "Macro-F1",
                "prec_macro": "Macro-Prec.", "auc_macro": "Macro-AUC"}


# ------------------------------------------------------------------- loading
def load_source(res, prefix, mapping):
    f, p = res / f"{prefix}_folds.csv", res / f"{prefix}_preds.pkl"
    if not (f.exists() and p.exists()):
        print(f"[skip] {prefix}: result files not found")
        return None
    d = pd.read_csv(f)
    d = d[d.model.isin(mapping)].copy()
    d["model"] = d.model.map(mapping)
    raw = pickle.load(open(p, "rb"))
    preds = {}
    for k, v in raw.items():
        m, r, fo = k.split("|")
        if m in mapping:
            preds.setdefault(mapping[m], {})[(int(r[1:]), int(fo[1:]))] = v
    return d, preds


def pooled(preds_m, r, n):
    """Pooled out-of-fold predictions of repeat r (None if incomplete)."""
    pred = np.full(n, -1)
    scores = np.full((n, N_CLASSES), np.nan)
    for (rr, _), e in preds_m.items():
        if rr == r:
            pred[e["idx"]] = e["y_pred"]
            scores[e["idx"]] = e["scores"]
    return (pred, scores) if (pred >= 0).all() else (None, None)


# ------------------------------------------------------------------- metrics
def cm_of(y, p):
    return np.bincount(y * N_CLASSES + p, minlength=N_CLASSES ** 2).reshape(N_CLASSES, N_CLASSES)


def metrics_from_cm(cm):
    """cm: (..., 8, 8) true x predicted. Returns uar, macro-F1 arrays."""
    cm = cm.astype(float)
    diag = np.diagonal(cm, axis1=-2, axis2=-1)
    rec = diag / np.maximum(cm.sum(-1), 1)
    prec = diag / np.maximum(cm.sum(-2), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    return rec.mean(-1), f1.mean(-1)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def fmt_p(p):
    return "<0.001" if p < 1e-3 else f"{p:.3f}"


def ms(x):
    return f"{np.mean(x):.3f} ± {np.std(x, ddof=1):.3f}" if len(x) > 1 else f"{np.mean(x):.3f}"


def latex_table(df, caption, label):
    cols = "l" + "c" * (df.shape[1] - 1)
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\footnotesize", rf"\begin{{tabular}}{{{cols}}}", r"\hline",
             " & ".join(df.columns) + r" \\", r"\hline"]
    for _, row in df.iterrows():
        lines.append(" & ".join(str(v).replace("±", r"$\pm$").replace("%", r"\%")
                                .replace("_", r"\_") for v in row) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


# ---------------------------------------------------------------------- main
def main(out_dir):
    out = Path(out_dir)
    res, tab, fig = out / "results", out / "tables", out / "figures"
    tab.mkdir(exist_ok=True), fig.mkdir(exist_ok=True)
    df = pd.read_csv(out / "metadata.csv")
    y = df.label.to_numpy()
    n = len(df)

    folds_df, preds = [], {}
    for prefix, mapping in MAIN_SOURCES:
        got = load_source(res, prefix, mapping)
        if got:
            folds_df.append(got[0]); preds.update(got[1])
    folds_df = pd.concat(folds_df, ignore_index=True)
    order = [m for m in ORDER if m in set(folds_df.model)]
    print("Models found:", order)

    # ---------------------------------------------------------- tables I, II
    def overall(d, name, caption, label):
        rows = []
        for m in order:
            s = d[d.model == m]
            if s.empty:
                continue
            rows.append({"Model": m, "Folds": len(s),
                         **{METRIC_LABEL[k]: ms(s[k]) for k in METRICS},
                         "Fit time (s)": f"{s.train_time_s.mean():.0f}"})
        t = pd.DataFrame(rows)
        t.to_csv(tab / f"{name}.csv", index=False)
        (tab / f"{name}.tex").write_text(latex_table(t, caption, label))
        print(f"\n=== {name} ===\n{t.to_string(index=False)}")

    overall(folds_df, "table1_overall",
            "Speaker-independent results, mean $\\pm$ std over folds (CNN: 6 folds, others: 18).",
            "tab:overall")
    overall(folds_df[folds_df.repeat == 0], "table2_repeat0",
            "Results on the same 6 speaker-independent folds (repeat 0) for all models.",
            "tab:repeat0")

    # --------------------------------------------- pooled predictions, CMs
    pool = {m: {r: pooled(preds[m], r, n) for r in range(3)} for m in order}
    cms, per_class, confusions = {}, [], []
    for m in order:
        p0, _ = pool[m][0]
        if p0 is None:
            continue
        cm = cm_of(y, p0)
        cms[m] = cm
        rec = cm.diagonal() / cm.sum(1)
        per_class.append({"Model": m, **{EMO[i]: round(rec[i], 3) for i in range(N_CLASSES)}})
        norm = cm / cm.sum(1, keepdims=True)
        off = [(norm[i, j], i, j) for i in range(N_CLASSES) for j in range(N_CLASSES) if i != j]
        for v, i, j in sorted(off, reverse=True)[:3]:
            confusions.append({"Model": m, "true": EMO[i], "predicted_as": EMO[j], "rate": round(v, 3)})
    pd.DataFrame(per_class).to_csv(tab / "per_class_recall.csv", index=False)
    pd.DataFrame(confusions).to_csv(tab / "top_confusions.csv", index=False)
    print("\n=== Per-class recall (repeat 0, pooled) ===\n", pd.DataFrame(per_class).to_string(index=False))
    print("\n=== Top-3 confusions per model ===\n", pd.DataFrame(confusions).to_string(index=False))

    # ------------------------------------------------ Wilcoxon / paired t
    P = folds_df.pivot_table(index=["repeat", "fold"], columns="model", values="f1_macro")
    stat_rows = []

    def add_family(label, frame, pairs):
        fam = []
        for a, b in pairs:
            x, z = frame[a].to_numpy(), frame[b].to_numpy()
            try:
                W, pw = wilcoxon(x, z)
            except ValueError:
                W, pw = np.nan, 1.0
            t, pt = ttest_rel(x, z)
            fam.append({"family": label, "model_a": a, "model_b": b, "n_folds": len(x),
                        "mean_diff_F1(a-b)": round(float(np.mean(x - z)), 4),
                        "wilcoxon_W": W, "wilcoxon_p": pw, "ttest_p": pt})
        adj = holm([r["wilcoxon_p"] for r in fam])
        for r, a in zip(fam, adj):
            r["wilcoxon_p_holm"] = a
        stat_rows.extend(fam)

    w18 = [m for m in W18 if m in P.columns]
    add_family("18 folds, all pairs", P[w18].dropna(), list(itertools.combinations(w18, 2)))
    if "CNN-BiLSTM" in P.columns:
        P0 = P.xs(0, level="repeat").dropna()
        others = [m for m in order if m != "CNN-BiLSTM"]
        add_family("6 folds (repeat 0), CNN vs others", P0, [("CNN-BiLSTM", m) for m in others])
    stats = pd.DataFrame(stat_rows)
    stats.to_csv(tab / "wilcoxon_ttest.csv", index=False)
    show = stats.copy()
    for c in ("wilcoxon_p", "ttest_p", "wilcoxon_p_holm"):
        show[c] = show[c].map(fmt_p)
    print("\n=== Paired tests on macro-F1 (Holm within each family) ===\n",
          show.drop(columns="wilcoxon_W").to_string(index=False))

    # ----------------------------------------------------------- McNemar
    mc_rows = []
    for r in range(3):
        avail = [m for m in order if pool[m][r][0] is not None]
        fam = []
        for a, b in itertools.combinations(avail, 2):
            pa, pb = pool[a][r][0], pool[b][r][0]
            ca, cb = pa == y, pb == y
            n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())   # a right/b wrong, a wrong/b right
            p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 > 0 else 1.0
            fam.append({"repeat": r, "model_a": a, "model_b": b, "a_only_correct": n01,
                        "b_only_correct": n10, "mcnemar_exact_p": p})
        adj = holm([f["mcnemar_exact_p"] for f in fam]) if fam else []
        for f_, a_ in zip(fam, adj):
            f_["p_holm"] = a_
        mc_rows.extend(fam)
    mc = pd.DataFrame(mc_rows)
    mc.to_csv(tab / "mcnemar.csv", index=False)
    mshow = mc.copy()
    for c in ("mcnemar_exact_p", "p_holm"):
        mshow[c] = mshow[c].map(fmt_p)
    print("\n=== McNemar exact test on pooled predictions (repeat 0) ===\n",
          mshow[mshow.repeat == 0].drop(columns="repeat").to_string(index=False))

    # ----------------------------------------------- actor-level bootstrap
    actors = df.actor.to_numpy()
    uniq = np.unique(actors)
    per_actor = {m: np.stack([cm_of(y[actors == a], pool[m][0][0][actors == a]) for a in uniq])
                 for m in order if pool[m][0][0] is not None}
    rng = np.random.default_rng(SEED)
    samples = rng.integers(0, len(uniq), size=(N_BOOT, len(uniq)))

    def boot(m):
        uar, f1 = [], []
        for s in range(0, N_BOOT, 1000):
            cm_b = per_actor[m][samples[s:s + 1000]].sum(1)
            u, f = metrics_from_cm(cm_b)
            uar.append(u); f1.append(f)
        return np.concatenate(uar), np.concatenate(f1)

    boots = {m: boot(m) for m in per_actor}
    ci_rows = []
    for m, (u, f) in boots.items():
        pu, pf = metrics_from_cm(per_actor[m].sum(0))
        ci_rows.append({"Model": m, "UAR": f"{pu:.3f}", "UAR 95% CI": f"[{np.percentile(u, 2.5):.3f}, {np.percentile(u, 97.5):.3f}]",
                        "Macro-F1": f"{pf:.3f}", "F1 95% CI": f"[{np.percentile(f, 2.5):.3f}, {np.percentile(f, 97.5):.3f}]"})
    ci = pd.DataFrame(ci_rows)
    ci.to_csv(tab / "bootstrap_ci.csv", index=False)
    print("\n=== Actor-level bootstrap CIs (repeat 0, 10,000 resamples) ===\n", ci.to_string(index=False))

    key_pairs = [("WavLM+LR", "SVM (all feats)"), ("SVM (all feats)", "XGBoost"),
                 ("SVM (all feats)", "SVM (MI-200)"), ("SVM (all feats)", "CNN-BiLSTM"),
                 ("XGBoost", "CNN-BiLSTM"), ("WavLM+LR", "CNN-BiLSTM")]
    d_rows = []
    for a, b in key_pairs:
        if a in boots and b in boots:
            for k, name in ((0, "UAR"), (1, "Macro-F1")):
                d = boots[a][k] - boots[b][k]
                lo, hi = np.percentile(d, [2.5, 97.5])
                d_rows.append({"a": a, "b": b, "metric": name, "diff(a-b)": round(float(d.mean()), 3),
                               "95% CI": f"[{lo:.3f}, {hi:.3f}]", "excludes_0": bool(lo > 0 or hi < 0)})
    dd = pd.DataFrame(d_rows)
    dd.to_csv(tab / "bootstrap_paired_differences.csv", index=False)
    print("\n=== Paired actor-bootstrap differences ===\n", dd.to_string(index=False))

    # -------------------------------------------------------- ablations
    abl_defs = [("trackA_aug0_selmi_all", {"nb": "NB (PCA)", "svm": "SVM (MI-200)", "rf": "RF"}, "No augmentation"),
                ("trackA_aug1_selmi_mfcc", {"svm": "SVM (MI-200)", "rf": "RF"}, "MFCC-only features")]
    abl_rows, abl_plot = [], []
    base = folds_df.set_index(["model", "repeat", "fold"])
    for prefix, mapping, label in abl_defs:
        got = load_source(res, prefix, mapping)
        if not got:
            continue
        for m in mapping.values():
            a = got[0][got[0].model == m].set_index(["repeat", "fold"]).f1_macro
            b = base.loc[m].f1_macro
            j = pd.concat([b, a], axis=1, keys=["base", "abl"]).dropna()
            abl_rows.append((label, m, j))
    if "SVM (all feats)" in order:
        a = base.loc["SVM (all feats)"].f1_macro
        b = base.loc["SVM (MI-200)"].f1_macro
        abl_rows.append(("No feature selection", "SVM (MI-200)", pd.concat([b, a], axis=1, keys=["base", "abl"]).dropna()))
    table = []
    for label, m, j in abl_rows:
        try:
            _, pw = wilcoxon(j.abl, j.base)
        except ValueError:
            pw = 1.0
        table.append({"Ablation": label, "Model": m, "Baseline F1": f"{j.base.mean():.3f}",
                      "Ablated F1": f"{j.abl.mean():.3f}", "Diff": f"{(j.abl - j.base).mean():+.3f}",
                      "n": len(j), "Wilcoxon p": fmt_p(pw)})
        abl_plot.append((label, m, j.base, j.abl))
    at = pd.DataFrame(table)
    at.to_csv(tab / "ablations.csv", index=False)
    print("\n=== Ablations (macro-F1, paired by fold) ===\n", at.to_string(index=False))

    # ---------------------------------------------------------- figures
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "figure.dpi": 150})

    # Fig 1: confusion matrices
    ms_ = list(cms)
    ncols = 4
    nrows = int(np.ceil(len(ms_) / ncols))
    f1_, axs = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 3.2 * nrows), squeeze=False,
                            constrained_layout=True)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, m in zip(axs.ravel(), ms_):
        ax.axis("on")
        norm = cms[m] / cms[m].sum(1, keepdims=True)
        im = ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
        for i in range(N_CLASSES):
            for j in range(N_CLASSES):
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=5,
                        color="white" if norm[i, j] > 0.5 else "black")
        ax.set_xticks(range(N_CLASSES)); ax.set_xticklabels(SHORT, rotation=90)
        ax.set_yticks(range(N_CLASSES)); ax.set_yticklabels(SHORT)
        ax.set_title(f"{m} (UAR {metrics_from_cm(cms[m])[0]:.3f})")
        ax.set_xlabel("Predicted emotion"); ax.set_ylabel("True emotion", labelpad=2)
    f1_.colorbar(im, ax=axs.ravel().tolist(), shrink=0.6, label="Row-normalised rate")
    f1_.savefig(fig / "fig1_confusion_matrices.png", dpi=300, bbox_inches="tight")

    # Fig 2: macro-averaged ROC (identical axes)
    f2, ax = plt.subplots(figsize=(3.6, 3.4))
    grid = np.linspace(0, 1, 201)
    for m in ms_:
        _, sc = pool[m][0]
        tprs = []
        for c in range(N_CLASSES):
            fpr, tpr, _ = roc_curve(y == c, sc[:, c])
            tprs.append(np.interp(grid, fpr, tpr))
        mt = np.mean(tprs, 0)
        ax.plot(grid, mt, label=f"{m} (AUC {np.trapezoid(mt, grid):.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.0)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.legend(fontsize=5.5, loc="lower right")
    f2.savefig(fig / "fig2_roc_macro.png", dpi=300, bbox_inches="tight")

    # Fig 3: fold-wise macro-F1 distribution
    f3, ax = plt.subplots(figsize=(6.2, 3.0))
    data = [folds_df[folds_df.model == m].f1_macro.to_numpy() for m in order]
    ax.boxplot(data, showmeans=True)
    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels([f"{m}\n(n={len(d)})" for m, d in zip(order, data)], fontsize=6)
    ax.set_ylim(0.25, 0.95); ax.set_ylabel("Macro-F1 per fold")
    ax.grid(axis="y", alpha=0.3)
    f3.savefig(fig / "fig3_fold_f1_boxplot.png", dpi=300, bbox_inches="tight")

    # Fig 4: WavLM layer-wise
    lw_path = res / "wavlm_lr_layerwise.csv"
    if lw_path.exists():
        lw = pd.read_csv(lw_path)
        g = lw.groupby("layer")[["val_f1", "test_uar"]].agg(["mean", "std"])
        f4, ax = plt.subplots(figsize=(3.6, 2.8))
        for col, lab in (("val_f1", "Validation macro-F1"), ("test_uar", "Test UAR")):
            ax.errorbar(g.index, g[col]["mean"], yerr=g[col]["std"], marker="o", ms=3, capsize=2, label=lab)
        ax.set_xlabel("WavLM layer (0 = CNN front-end output)"); ax.set_ylabel("Score")
        ax.set_ylim(0.4, 0.95); ax.grid(alpha=0.3); ax.legend(fontsize=6)
        f4.savefig(fig / "fig4_wavlm_layerwise.png", dpi=300, bbox_inches="tight")
        sel = folds_df[folds_df.model == "WavLM+LR"].params.map(lambda s: json.loads(s)["layer"])
        print("\nWavLM layer selected per fold (counts):", sel.value_counts().sort_index().to_dict())

    # Fig 5: ablations, shared y axis
    if abl_plot:
        labels = list(dict.fromkeys(a[0] for a in abl_plot))
        f5, axs5 = plt.subplots(1, len(labels), figsize=(2.6 * len(labels), 2.8), sharey=True)
        axs5 = np.atleast_1d(axs5)
        for ax, lab in zip(axs5, labels):
            items = [a for a in abl_plot if a[0] == lab]
            x = np.arange(len(items))
            ax.bar(x - 0.2, [i[2].mean() for i in items], 0.4, yerr=[i[2].std() for i in items], capsize=2, label="Baseline")
            ax.bar(x + 0.2, [i[3].mean() for i in items], 0.4, yerr=[i[3].std() for i in items], capsize=2, label="Ablated")
            ax.set_xticks(x); ax.set_xticklabels([i[1] for i in items], fontsize=6)
            ax.set_title(lab); ax.set_ylim(0.3, 0.7); ax.grid(axis="y", alpha=0.3)
        axs5[0].set_ylabel("Macro-F1"); axs5[0].legend(fontsize=6)
        f5.savefig(fig / "fig5_ablations.png", dpi=300, bbox_inches="tight")

    # Fig 6: feature-family importance (RF, XGBoost)
    imp = {}
    for m, nm in (("rf", "RF"), ("xgb", "XGBoost")):
        p = res / f"trackA_aug1_selmi_all_importance_{m}.csv"
        if p.exists():
            imp[nm] = pd.read_csv(p)
    if imp:
        fam_tabs = {}
        for nm, d in imp.items():
            d = d.copy()
            d["family"] = d.feature.str.split("__").str[0].str.rsplit("_", n=1).str[0]
            d["stat"] = d.feature.str.split("__").str[1]
            d["importance"] = 100 * d.importance / d.importance.sum()
            fam_tabs[nm] = (d.groupby("family").importance.sum().sort_values(ascending=False),
                            d.groupby("stat").importance.sum().sort_values(ascending=False))
            print(f"\nTop-10 features ({nm}):\n", d.head(10)[["feature", "importance"]].round(2).to_string(index=False))
            print(f"Share by statistic ({nm}, %):", fam_tabs[nm][1].round(1).to_dict())
        pd.concat({k: v[0] for k, v in fam_tabs.items()}, axis=1).round(2).to_csv(tab / "importance_by_family.csv")
        f6, axs6 = plt.subplots(1, len(imp), figsize=(3.2 * len(imp), 2.8), sharex=True)
        axs6 = np.atleast_1d(axs6)
        xmax = max(v[0].max() for v in fam_tabs.values()) * 1.1
        for ax, (nm, (fam, _)) in zip(axs6, fam_tabs.items()):
            ax.barh(fam.index[::-1], fam.values[::-1])
            ax.set_title(nm); ax.set_xlim(0, xmax); ax.set_xlabel("Share of total importance (%)")
        f6.savefig(fig / "fig6_feature_family_importance.png", dpi=300, bbox_inches="tight")

    print(f"\nTables  -> {tab}\nFigures -> {fig}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="./outputs")
    main(ap.parse_args().out_dir)
