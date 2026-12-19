"""
CS-272 CEP - Speech Emotion Recognition on RAVDESS
Step 8: paired statistical tests for the noise-robustness experiment.

For each noise protocol (window / speech-only) and each SNR, the reference
model (default WavLM+LR) is compared with every other model on macro-F1 over
the 6 repeat-0 folds: exact Wilcoxon signed-rank test and paired t-test, with
Holm correction across the comparisons of one (protocol, SNR) cell.

Power note: with 6 paired folds the smallest attainable two-sided Wilcoxon
p-value is 0.03125 and, after Holm correction over 6 comparisons, 0.1875.
The paired t-test has more power but assumes approximately normal differences.
Read non-significant results as "no evidence of a difference", not as
equivalence.

Usage
    python ser_step8_noise_stats.py --out_dir ./outputs
    python ser_step8_noise_stats.py --out_dir ./outputs --ref XGBoost
Output
    tables/noise_paired_tests.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj, running = np.empty_like(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def fmt(p):
    return "<0.001" if p < 1e-3 else f"{p:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="./outputs")
    ap.add_argument("--ref", default="WavLM+LR")
    args = ap.parse_args()
    out = Path(args.out_dir)

    rows = []
    for region, fname in (("window", "noise_robustness_folds.csv"),
                          ("speech-only", "noise_robustness_folds_speech.csv")):
        f = out / "results" / fname
        if not f.exists():
            print(f"[skip] {fname} not found")
            continue
        d = pd.read_csv(f)
        d["condition"] = d.condition.astype(str)
        for cond in [c for c in d.condition.unique() if c != "clean"]:
            piv = d[d.condition == cond].pivot(index="fold", columns="model", values="f1_macro")
            if args.ref not in piv:
                continue
            cell = []
            for m in [c for c in piv.columns if c != args.ref]:
                a, b = piv[args.ref].to_numpy(), piv[m].to_numpy()
                try:
                    pw = wilcoxon(a, b).pvalue
                except ValueError:
                    pw = 1.0
                cell.append({"protocol": region, "SNR_dB": cond, "ref": args.ref, "other": m,
                             "ref_F1": round(a.mean(), 3), "other_F1": round(b.mean(), 3),
                             "mean_diff": round(float((a - b).mean()), 3),
                             "wilcoxon_p": pw, "ttest_p": ttest_rel(a, b).pvalue})
            adj = holm([c["wilcoxon_p"] for c in cell])
            adj_t = holm([c["ttest_p"] for c in cell])
            for c, x, y in zip(cell, adj, adj_t):
                c["wilcoxon_p_holm"], c["ttest_p_holm"] = x, y
            rows.extend(cell)

    res = pd.DataFrame(rows)
    (out / "tables").mkdir(exist_ok=True)
    res.to_csv(out / "tables" / "noise_paired_tests.csv", index=False)
    show = res.copy()
    for c in ("wilcoxon_p", "ttest_p", "wilcoxon_p_holm", "ttest_p_holm"):
        show[c] = show[c].map(fmt)
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
