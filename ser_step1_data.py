"""
CS-272 CEP - Speech Emotion Recognition on RAVDESS
Step 1: metadata parsing and speaker-independent fold generation.

Usage:
    python ser_step1_data.py --data_root /path/to/ravdess --out_dir ./outputs

data_root can be the folder that contains Actor_01 ... Actor_24 (searched
recursively). Only speech clips (modality 03, vocal channel 01) are kept.

Design:
  * 6 folds x 4 test actors (2 male + 2 female) per repeat.
  * 3 repeats with different actor groupings (seeds 42, 43, 44) -> 18 paired
    scores for Wilcoxon tests later.
  * Inside each training set, 4 actors (2M + 2F) are held out as a validation
    set for hyperparameter tuning / early stopping. Test actors are never
    used for tuning.

Other scripts import `load_metadata` and `get_split`.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_FOLDS = 6
N_REPEATS = 3
N_VAL_ACTORS_PER_GENDER = 2

EMOTIONS = {1: "neutral", 2: "calm", 3: "happy", 4: "sad",
            5: "angry", 6: "fearful", 7: "disgust", 8: "surprised"}
INTENSITY = {1: "normal", 2: "strong"}


def parse_ravdess(data_root):
    """Build a metadata table from RAVDESS filenames.

    Filename: modality-vocal-emotion-intensity-statement-repetition-actor.wav
    """
    rows = []
    for p in sorted(Path(data_root).rglob("*.wav")):
        parts = p.stem.split("-")
        if len(parts) != 7:
            continue
        try:
            mod, voc, emo, inten, stmt, rep, actor = map(int, parts)
        except ValueError:
            continue
        if mod != 3 or voc != 1:  # keep audio-only speech, drop song
            continue
        rows.append({
            "path": str(p),
            "emotion_id": emo,
            "emotion": EMOTIONS[emo],
            "intensity": INTENSITY[inten],
            "statement": stmt,
            "repetition": rep,
            "actor": actor,
            "gender": "male" if actor % 2 == 1 else "female",
        })
    df = pd.DataFrame(rows)
    if df.empty:
        raise FileNotFoundError(f"No RAVDESS speech .wav files found under {data_root}")
    df["label"] = df["emotion_id"] - 1  # 0..7 for models
    return df.reset_index(drop=True)


def make_folds(df, seed):
    """One repeat: list of dicts with train/val/test actor lists."""
    rng = np.random.default_rng(seed)
    males = sorted(df.loc[df.gender == "male", "actor"].unique())
    females = sorted(df.loc[df.gender == "female", "actor"].unique())
    males = list(rng.permutation(males))
    females = list(rng.permutation(females))
    per_fold = len(males) // N_FOLDS  # 2 per gender for 12 / 6

    folds = []
    for k in range(N_FOLDS):
        test_m = males[k * per_fold:(k + 1) * per_fold]
        test_f = females[k * per_fold:(k + 1) * per_fold]
        rest_m = [a for a in males if a not in test_m]
        rest_f = [a for a in females if a not in test_f]
        vrng = np.random.default_rng(seed * 1000 + k)
        val_m = list(vrng.choice(rest_m, N_VAL_ACTORS_PER_GENDER, replace=False))
        val_f = list(vrng.choice(rest_f, N_VAL_ACTORS_PER_GENDER, replace=False))
        test = sorted(int(a) for a in test_m + test_f)
        val = sorted(int(a) for a in val_m + val_f)
        train = sorted(int(a) for a in rest_m + rest_f if int(a) not in val)
        folds.append({"fold": k, "train_actors": train,
                      "val_actors": val, "test_actors": test})
    return folds


def build_all_folds():
    return {f"repeat_{r}": make_folds_cached(r) for r in range(N_REPEATS)}


_DF = None


def make_folds_cached(r):
    return make_folds(_DF, SEED + r)


def sanity_checks(df, all_folds):
    assert len(df) == 1440, f"Expected 1440 speech clips, found {len(df)}"
    assert df.actor.nunique() == 24
    counts = df.emotion.value_counts()
    assert counts["neutral"] == 96 and (counts.drop("neutral") == 192).all()
    for rep, folds in all_folds.items():
        tested = []
        for f in folds:
            tr, va, te = map(set, (f["train_actors"], f["val_actors"], f["test_actors"]))
            assert not (tr & va) and not (tr & te) and not (va & te), "actor leakage"
            assert len(te) == 4 and len(va) == 4 and len(tr) == 16
            tested += list(te)
        assert sorted(tested) == list(range(1, 25)), f"{rep}: each actor must be tested once"
    print("All sanity checks passed (no speaker overlap, every actor tested once per repeat).")


def load_metadata(out_dir):
    return pd.read_csv(Path(out_dir) / "metadata.csv")


def get_split(df, folds_json, repeat, fold):
    """Return (train_idx, val_idx, test_idx) as index arrays into df."""
    f = folds_json[f"repeat_{repeat}"][fold]
    idx = lambda actors: df.index[df.actor.isin(actors)].to_numpy()
    return idx(f["train_actors"]), idx(f["val_actors"]), idx(f["test_actors"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data_root",
        default=r"E:\CE-45\sem7\AI\CEP\datasets\Audio_Speech_Actors_01-24 (1)",
    )
    ap.add_argument("--out_dir", default="./outputs")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    _DF = parse_ravdess(args.data_root)
    all_folds = build_all_folds()
    sanity_checks(_DF, all_folds)

    _DF.to_csv(out / "metadata.csv", index=False)
    with open(out / "folds.json", "w") as fh:
        json.dump(all_folds, fh, indent=2)

    print(f"\nClips: {len(_DF)} | Actors: {_DF.actor.nunique()}")
    print("\nClips per emotion:\n", _DF.emotion.value_counts().sort_index().to_string())
    print("\nExample (repeat_0, fold 0):", json.dumps(all_folds["repeat_0"][0]))
    print(f"\nSaved {out/'metadata.csv'} and {out/'folds.json'}")
