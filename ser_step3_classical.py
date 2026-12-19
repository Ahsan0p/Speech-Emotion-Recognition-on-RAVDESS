"""
CS-272 CEP - Speech Emotion Recognition on RAVDESS
Step 3: classical models on Track A (tabular acoustic descriptors).

Models
    nb   : PCA-whitened Gaussian Naive Bayes (generative baseline)
    svm  : RBF SVM on standardised, mutual-information-selected features
    rf   : Random Forest (all features)
    xgb  : XGBoost (all features)

Protocol (per repeat r in 0..2, per fold f in 0..5)  ->  18 paired scores
    1. Train actors (16) -> features of original + augmented clips.
       Validation actors (4) and test actors (4) -> original clips only.
    2. Scaler / PCA / mutual-information selection are fitted on the training
       actors only.
    3. Hyperparameters are chosen by macro-F1 on the validation actors.
    4. The chosen configuration is refitted on train + validation actors
       (all variants) and evaluated ONCE on the test actors.
    Test actors are never used for fitting, selection or tuning.

Usage
    python ser_step3_classical.py --out_dir ./outputs --repeats 1      # quick run
    python ser_step3_classical.py --out_dir ./outputs                  # full (3 repeats)
    # ablations (each writes its own result files, identified by a tag):
    python ser_step3_classical.py --out_dir ./outputs --aug 0
    python ser_step3_classical.py --out_dir ./outputs --select none
    python ser_step3_classical.py --out_dir ./outputs --feature_set mfcc

Outputs (in <out_dir>/results/):
    trackA_<tag>_folds.csv        one row per (model, repeat, fold)
    trackA_<tag>_preds.pkl        out-of-fold predictions and scores
    trackA_<tag>_importance_*.csv mean feature importance (rf, xgb)
    (in <out_dir>/models/ for repeat 0: fitted pipelines, used later for the
     latency, model size and noise-robustness experiments)
"""
import argparse
import json
import pickle
import time
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, dump
from scipy.stats import wilcoxon
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, roc_auc_score)
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

SEED = 42
N_CLASSES = 8
N_VARIANTS_AUG = 6  # orig + 5 augmentations (see step 2)
MFCC_PREFIXES = ("mfcc_", "dmfcc_", "ddmfcc_")


# ------------------------------------------------------------------ data access
def rows(X, df, actors, n_var):
    """Feature rows (and labels) of the given actors for the first n_var variants."""
    src = df.index[df.actor.isin(actors)].to_numpy()
    Xs = np.concatenate([X[v][src] for v in range(n_var)])
    ys = np.tile(df.label.to_numpy()[src], n_var)
    return Xs, ys, src


# ---------------------------------------------------------------------- metrics
def auc_ovr(y, scores):
    aucs = [roc_auc_score(y == c, scores[:, c]) for c in range(N_CLASSES) if (y == c).any()]
    return float(np.mean(aucs))


def get_scores(model, Z):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(Z)
    return model.decision_function(Z)


def compute_metrics(y, pred, scores):
    return {
        "acc": accuracy_score(y, pred),                      # weighted accuracy
        "uar": balanced_accuracy_score(y, pred),             # unweighted average recall
        "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
        "prec_macro": precision_score(y, pred, average="macro", zero_division=0),
        "auc_macro": auc_ovr(y, scores),
    }


# ----------------------------------------------------------------------- models
class SlicedNB:
    """Gaussian NB on the first k PCA-whitened components."""
    def __init__(self, k, var_smoothing):
        self.k = k
        self.nb = GaussianNB(var_smoothing=var_smoothing, priors=np.full(N_CLASSES, 1 / N_CLASSES))

    def fit(self, Z, y):
        self.nb.fit(Z[:, :self.k], y)
        return self

    def predict(self, Z):
        return self.nb.predict(Z[:, :self.k])

    def predict_proba(self, Z):
        return self.nb.predict_proba(Z[:, :self.k])


def fit_nb(p, Z, y):
    return SlicedNB(p["k"], p["var_smoothing"]).fit(Z, y)


def fit_svm(p, Z, y):
    return SVC(kernel="rbf", C=p["C"], gamma=p["gamma_mult"] / Z.shape[1],
               class_weight="balanced", decision_function_shape="ovr",
               random_state=SEED).fit(Z, y)


def fit_rf(p, Z, y):
    return RandomForestClassifier(n_estimators=200, min_samples_leaf=p["min_samples_leaf"],
                                  max_features="sqrt", class_weight="balanced",
                                  n_jobs=-1, random_state=SEED).fit(Z, y)


def fit_xgb(p, Z, y):
    return XGBClassifier(n_estimators=200, max_depth=p["max_depth"], learning_rate=0.1,
                         subsample=0.8, colsample_bytree=0.5, tree_method="hist",
                         objective="multi:softprob", n_jobs=-1, random_state=SEED,
                         verbosity=0).fit(Z, y, sample_weight=compute_sample_weight("balanced", y))


GRIDS = {
    "nb": [{"k": k, "var_smoothing": v} for k in (20, 40, 80) for v in (1e-9, 1e-3)],
    "svm": [{"C": C, "gamma_mult": g} for C in (1, 10, 100) for g in (0.5, 1.0, 2.0)],
    "rf": [{"min_samples_leaf": m} for m in (2, 5)],
    "xgb": [{"max_depth": d} for d in (3, 5)],
}
FIT = {"nb": fit_nb, "svm": fit_svm, "rf": fit_rf, "xgb": fit_xgb}


def val_score(fit_fn, p, Ztr, ytr, Zva, yva):
    m = fit_fn(p, Ztr, ytr)
    return f1_score(yva, m.predict(Zva), average="macro", zero_division=0)


def tune(name, Ztr, ytr, Zva, yva):
    grid, fit_fn = GRIDS[name], FIT[name]
    if name == "svm":   # single-threaded estimator -> parallelise over the grid
        scores = Parallel(n_jobs=-1)(delayed(val_score)(fit_fn, p, Ztr, ytr, Zva, yva) for p in grid)
    else:
        scores = [val_score(fit_fn, p, Ztr, ytr, Zva, yva) for p in grid]
    best = int(np.argmax(scores))
    return grid[best], float(scores[best])


# -------------------------------------------------------------------- one fold
def run_fold(df, X, folds, r, f, args, names, cols, models, store, importances, rows_out):
    n_var = N_VARIANTS_AUG if args.aug else 1
    fd = folds[f"repeat_{r}"][f]
    tr_a, va_a, te_a = fd["train_actors"], fd["val_actors"], fd["test_actors"]

    Xtr, ytr, _ = rows(X, df, tr_a, n_var)
    Xva, yva, _ = rows(X, df, va_a, 1)
    Xfu, yfu, _ = rows(X, df, tr_a + va_a, n_var)
    Xte, yte, te_idx = rows(X, df, te_a, 1)

    scaler = StandardScaler().fit(Xtr)              # fitted on training actors only
    S = {k: scaler.transform(v) for k, v in dict(tr=Xtr, va=Xva, fu=Xfu, te=Xte).items()}

    for name in models:
        t0 = time.time()
        bundle = {"cols": cols, "scaler": None, "selector": None, "pca": None}
        if name == "nb":
            pca = PCA(n_components=min(100, S["tr"].shape[1]), whiten=True,
                      random_state=SEED).fit(S["tr"])
            D = {k: pca.transform(v) for k, v in S.items()}
            bundle.update(scaler=scaler, pca=pca)
        elif name == "svm":
            if args.select == "mi":
                mi = partial(mutual_info_classif, random_state=SEED, n_jobs=-1)
                sel = SelectKBest(mi, k=min(args.k, S["tr"].shape[1])).fit(S["tr"], ytr)
                D = {k: sel.transform(v) for k, v in S.items()}
                bundle.update(selector=sel)
            else:
                D = S
            bundle.update(scaler=scaler)
        else:  # rf, xgb: trees need no scaling and use all features
            D = dict(tr=Xtr, va=Xva, fu=Xfu, te=Xte)

        best_p, best_val = tune(name, D["tr"], ytr, D["va"], yva)
        model = FIT[name](best_p, D["fu"], yfu)
        pred = model.predict(D["te"])
        scores = get_scores(model, D["te"])
        m = compute_metrics(yte, pred, scores)
        elapsed = time.time() - t0

        rows_out.append({"model": name, "repeat": r, "fold": f, "test_actors": str(te_a),
                         "params": json.dumps(best_p), "val_f1": best_val,
                         "n_train": len(yfu), "n_features": D["te"].shape[1],
                         "train_time_s": elapsed, **m})
        store[f"{name}|r{r}|f{f}"] = {"idx": te_idx, "y_true": yte, "y_pred": pred, "scores": scores}
        if name in ("rf", "xgb"):
            importances[name].append(model.feature_importances_)
        if r == 0 and args.save_models:
            bundle.update(model=model, params=best_p)
            dump(bundle, Path(args.out_dir) / "models" / f"trackA_{args.tag}_{name}_r0_f{f}.joblib",
                 compress=3)
        print(f"  r{r} f{f} {name:>3}: UAR={m['uar']:.3f} F1={m['f1_macro']:.3f} "
              f"acc={m['acc']:.3f} params={best_p} ({elapsed:.0f}s)", flush=True)


# ------------------------------------------------------------------------ main
if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="./outputs")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max_folds", type=int, default=None, help="limit folds per repeat (smoke test)")
    ap.add_argument("--models", nargs="+", default=["nb", "svm", "rf", "xgb"],
                    choices=["nb", "svm", "rf", "xgb"])
    ap.add_argument("--aug", type=int, default=1, help="1 = use augmented training data")
    ap.add_argument("--select", default="mi", choices=["mi", "none"],
                    help="feature selection for the SVM (mutual information top-k)")
    ap.add_argument("--k", type=int, default=200)
    ap.add_argument("--feature_set", default="all", choices=["all", "mfcc"])
    ap.add_argument("--save_models", type=int, default=1, help="save repeat-0 pipelines")
    ap.add_argument("--tag_suffix", default="",
                    help="appended to the output tag so a partial rerun does not overwrite earlier results")
    args = ap.parse_args()
    args.tag = f"aug{args.aug}_sel{args.select}_{args.feature_set}{args.tag_suffix}"
    np.random.seed(SEED)

    out = Path(args.out_dir)
    (out / "results").mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(out / "metadata.csv")
    folds = json.load(open(out / "folds.json"))
    cache = np.load(out / "cache" / "trackA.npz", allow_pickle=True)
    X, names = cache["X"], [str(n) for n in cache["feature_names"]]
    cols = list(range(len(names)))
    if args.feature_set == "mfcc":
        cols = [i for i, n in enumerate(names) if n.startswith(MFCC_PREFIXES)]
        X = X[:, :, cols]
    names = [names[i] for i in cols]
    print(f"Tag: {args.tag} | features: {X.shape[2]} | models: {args.models}")

    rows_out, store = [], {}
    importances = {"rf": [], "xgb": []}
    t_start = time.time()
    for r in range(args.repeats):
        n_f = len(folds[f"repeat_{r}"])
        for f in range(min(n_f, args.max_folds or n_f)):
            run_fold(df, X, folds, r, f, args, names, cols, args.models, store, importances, rows_out)

    res = pd.DataFrame(rows_out)
    res.insert(0, "tag", args.tag)
    res.to_csv(out / "results" / f"trackA_{args.tag}_folds.csv", index=False)
    with open(out / "results" / f"trackA_{args.tag}_preds.pkl", "wb") as fh:
        pickle.dump(store, fh)
    for m, imps in importances.items():
        if imps:
            pd.DataFrame({"feature": names, "importance": np.mean(imps, axis=0)}) \
              .sort_values("importance", ascending=False) \
              .to_csv(out / "results" / f"trackA_{args.tag}_importance_{m}.csv", index=False)

    print("\n=== Mean +/- std over folds ===")
    summ = res.groupby("model")[["acc", "uar", "f1_macro", "prec_macro", "auc_macro", "train_time_s"]] \
              .agg(["mean", "std"]).round(3)
    print(summ.to_string())

    pivot = res.pivot_table(index=["repeat", "fold"], columns="model", values="f1_macro")
    if pivot.shape[1] >= 2 and pivot.shape[0] >= 6:
        top2 = pivot.mean().sort_values(ascending=False).index[:2]
        a, b = pivot[top2[0]], pivot[top2[1]]
        stat, p = wilcoxon(a, b)
        print(f"\nWilcoxon signed-rank on macro-F1 ({top2[0]} vs {top2[1]}, n={len(a)} paired folds): "
              f"W={stat:.1f}, p={p:.4f}")
    print(f"\nTotal time: {(time.time() - t_start) / 60:.1f} min")
