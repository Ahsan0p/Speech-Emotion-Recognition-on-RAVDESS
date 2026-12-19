"""
CS-272 CEP - Speech Emotion Recognition on RAVDESS
Step 2: preprocessing, augmentation and feature extraction (Track A + Track B).

Usage:
    python ser_step2_features.py --out_dir ./outputs
    python ser_step2_features.py --out_dir ./outputs --limit 20   # quick smoke test

Pipeline per clip:
    load (22,050 Hz, mono) -> trim silence (top_db=25) -> [augment]
    -> pad/truncate to 3.0 s -> features.

Augmentation and data leakage:
    Every clip is processed in 6 variants (orig + 5 augmentations). Features
    are cached for all variants, indexed by the SOURCE clip row in
    metadata.csv. At training time, use augmented rows only for source clips
    whose actor is in the training set (see `get_training_data` helper).
    Validation/test clips are always the "orig" variant, so no augmented copy
    of a test clip can ever reach a training set.

Outputs (in <out_dir>/cache/):
    trackA.npz : X (n_variants, 1440, 576) float32, feature_names, variants
    trackB.npz : X (n_variants, 1440, 128, T) float16 log-Mel, variants
"""
import argparse
import time
import warnings
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import skew

SEED = 42
SR = 22050
DURATION = 3.0
N_SAMPLES = int(SR * DURATION)
TOP_DB = 25
N_MFCC = 40
N_FFT = 2048
HOP = 512
N_MELS = 128

VARIANTS = ["orig", "noise", "pitch_up", "pitch_down", "stretch_slow", "stretch_fast"]


# ----------------------------------------------------------------- audio utils
def load_and_trim(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=TOP_DB)
    return y


def pad_truncate(y):
    if len(y) >= N_SAMPLES:
        return y[:N_SAMPLES]
    return np.pad(y, (0, N_SAMPLES - len(y)), mode="constant")


def add_awgn(y, snr_db, rng):
    """Additive white Gaussian noise at a given SNR (dB)."""
    p_signal = np.mean(y ** 2) + 1e-12
    p_noise = p_signal / (10 ** (snr_db / 10))
    return y + rng.normal(0.0, np.sqrt(p_noise), size=y.shape)


def augment(y, variant, rng):
    if variant == "orig":
        return y
    if variant == "noise":
        return add_awgn(y, rng.uniform(10, 30), rng)  # SNR drawn from 10-30 dB
    if variant == "pitch_up":
        return librosa.effects.pitch_shift(y, sr=SR, n_steps=2)
    if variant == "pitch_down":
        return librosa.effects.pitch_shift(y, sr=SR, n_steps=-2)
    if variant == "stretch_slow":
        return librosa.effects.time_stretch(y, rate=0.9)
    if variant == "stretch_fast":
        return librosa.effects.time_stretch(y, rate=1.1)
    raise ValueError(variant)


# --------------------------------------------------------------------- features
def frame_features(y):
    """Frame-level descriptor matrix, shape (n_rows, T), and row names."""
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP)
    d1 = librosa.feature.delta(mfcc, order=1)
    d2 = librosa.feature.delta(mfcc, order=2)
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    cent = librosa.feature.spectral_centroid(S=S, sr=SR)
    bw = librosa.feature.spectral_bandwidth(S=S, sr=SR)
    contrast = librosa.feature.spectral_contrast(S=S, sr=SR)  # 7 bands
    rolloff = librosa.feature.spectral_rolloff(S=S, sr=SR)
    rms = librosa.feature.rms(S=S, frame_length=N_FFT)
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP)
    chroma = librosa.feature.chroma_stft(S=S ** 2, sr=SR)  # 12 bins

    blocks = [("mfcc", mfcc), ("dmfcc", d1), ("ddmfcc", d2),
              ("centroid", cent), ("bandwidth", bw), ("contrast", contrast),
              ("rolloff", rolloff), ("rms", rms), ("zcr", zcr), ("chroma", chroma)]
    n_frames = min(b.shape[1] for _, b in blocks)
    mat = np.vstack([b[:, :n_frames] for _, b in blocks])
    names = [f"{n}_{i}" for n, b in blocks for i in range(b.shape[0])]
    return mat, names


def aggregate(mat):
    """mean, std, skewness, max over time for each descriptor row."""
    feats = np.concatenate([mat.mean(1), mat.std(1), skew(mat, axis=1), mat.max(1)])
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def feature_names():
    # Names only depend on the structure; compute from a short dummy signal.
    _, row_names = frame_features(np.random.default_rng(0).normal(size=N_SAMPLES).astype(np.float32))
    return [f"{r}__{s}" for s in ("mean", "std", "skew", "max") for r in row_names]


def log_mel(y):
    S = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    return librosa.power_to_db(S, ref=1.0).astype(np.float16)


# -------------------------------------------------------------------- pipeline
def process_clip(idx, path):
    """All variants for one clip. Returns (idx, A[n_var, F], B[n_var, n_mels, T])."""
    warnings.filterwarnings("ignore")
    y0 = load_and_trim(path)
    rng = np.random.default_rng(SEED + idx)
    A, B = [], []
    for v in VARIANTS:
        y = pad_truncate(augment(y0, v, rng)).astype(np.float32)
        mat, _ = frame_features(y)
        A.append(aggregate(mat))
        B.append(log_mel(y))
    return idx, np.stack(A), np.stack(B)


def get_training_data(cache_dir, df, train_actors, use_augmentation=True, track="A"):
    """Helper for later steps: rows for training actors only (augmented or not).

    Returns X, y, source_idx. Validation/test must use variant 'orig' only.
    """
    f = np.load(Path(cache_dir) / f"track{track}.npz", allow_pickle=True)
    X = f["X"]
    src = df.index[df.actor.isin(train_actors)].to_numpy()
    variants = range(len(VARIANTS)) if use_augmentation else [0]
    Xs = np.concatenate([X[v][src] for v in variants])
    ys = np.concatenate([df.label.to_numpy()[src] for _ in variants])
    srcs = np.concatenate([src for _ in variants])
    return Xs, ys, srcs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="./outputs")
    ap.add_argument("--n_jobs", type=int, default=-1)
    ap.add_argument("--limit", type=int, default=None, help="process only first N clips (smoke test)")
    args = ap.parse_args()

    out = Path(args.out_dir)
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(out / "metadata.csv")
    if args.limit:
        df = df.iloc[:args.limit]

    t0 = time.time()
    results = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(process_clip)(i, p) for i, p in zip(df.index, df.path))
    results.sort(key=lambda r: r[0])

    # (n_clips, n_var, ...) -> (n_var, n_clips, ...)
    XA = np.stack([r[1] for r in results]).transpose(1, 0, 2)
    XB = np.stack([r[2] for r in results]).transpose(1, 0, 2, 3)
    names = feature_names()
    assert XA.shape[2] == len(names)

    suffix = "_smoke" if args.limit else ""
    np.savez_compressed(cache / f"trackA{suffix}.npz", X=XA, feature_names=np.array(names),
                        variants=np.array(VARIANTS))
    np.savez(cache / f"trackB{suffix}.npz", X=XB, variants=np.array(VARIANTS))

    print(f"\nTrack A: {XA.shape}  (variants, clips, features)")
    print(f"Track B: {XB.shape}  (variants, clips, mel bins, frames)")
    print(f"NaN in Track A: {int(np.isnan(XA).sum())}")
    print(f"Elapsed: {time.time() - t0:.1f} s")
    print(f"Saved to {cache}")
