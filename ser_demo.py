"""
CS-272 CEP - Speech Emotion Recognition on RAVDESS
Demo: classify emotion from the laptop microphone (or from a WAV file) with the
models trained in steps 3-5.

The demo uses the saved repeat-0 models of one fold (default fold 0). Those
models were trained on 20 RAVDESS actors; the speaker in front of the
microphone is therefore an unseen speaker, as in the speaker-independent
evaluation of the paper. This is a qualitative demonstration, NOT a new
experiment: the models were trained on acted North American English recorded
in a studio, so results on spontaneous speech, other accents, laptop
microphones, and background noise can be considerably worse than the
reported test scores.

Setup
    pip install sounddevice            # microphone access (PortAudio is bundled on Windows)

Usage
    python ser_demo.py --list_devices
    python ser_demo.py --out_dir ./outputs                        # press Enter, speak for 3 s
    python ser_demo.py --out_dir ./outputs --mode live            # continuous, Ctrl+C to stop
    python ser_demo.py --out_dir ./outputs --wav some_clip.wav    # classify a file, no microphone
    python ser_demo.py --out_dir ./outputs --models wavlm xgb cnn svm

Available models (keys): wavlm, xgb, cnn, svm, rf, nb.
Level matching: because the energy descriptors matter for the handcrafted
models, the speech level is scaled to the median level of RAVDESS speech
(estimated once from 60 dataset clips). Disable with --no_level_match.
This step is part of the demo only and was not part of the evaluated pipeline.
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd

import ser_step2_features as s2
from ser_step5_wavlm import MODEL_NAME, N_SAMPLES as N16, SR as SR16, TOP_DB, valid_frames

EMOTIONS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
WINDOW_S = 3.0

MODEL_FILES = {
    "wavlm": ("WavLM+LR", "wavlm_lr_r0_f{f}.joblib"),
    "xgb": ("XGBoost", "trackA_aug1_selmi_all_xgb_r0_f{f}.joblib"),
    "cnn": ("CNN-BiLSTM", "trackB_cnn_r0_f{f}.pt"),
    "svm": ("SVM (all feats)", "trackA_aug1_selnone_all_models_svm_r0_f{f}.joblib"),
    "rf": ("RF", "trackA_aug1_selmi_all_rf_r0_f{f}.joblib"),
    "nb": ("NB (PCA)", "trackA_aug1_selmi_all_nb_r0_f{f}.joblib"),
}


class SlicedNB:
    """Compatibility class: step 3 pickled its Naive Bayes wrapper under __main__."""
    def predict(self, Z):
        return self.nb.predict(Z[:, :self.k])

    def predict_proba(self, Z):
        return self.nb.predict_proba(Z[:, :self.k])


def transform_A(b, X):
    X = X[:, b["cols"]]
    if b.get("scaler") is not None:
        X = b["scaler"].transform(X)
    if b.get("pca") is not None:
        X = b["pca"].transform(X)
    if b.get("selector") is not None:
        X = b["selector"].transform(X)
    return X


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class Classifier:
    def __init__(self, out_dir, fold, keys, threads, level_match):
        self.keys, self.bundles, self.torch = keys, {}, None
        self.wavlm = None
        for k in keys:
            name, tmpl = MODEL_FILES[k]
            path = Path(out_dir) / "models" / tmpl.format(f=fold)
            if not path.exists():
                raise FileNotFoundError(f"{path} not found (model '{k}'); run the training step first")
            if k == "cnn":
                import torch
                from ser_step4_cnn_bilstm import CNNBiLSTM
                self.torch = torch
                if threads:
                    torch.set_num_threads(threads)
                ck = torch.load(path, weights_only=False)
                net = CNNBiLSTM(dropout=ck["hp"]["dropout"])
                net.load_state_dict(ck["state_dict"])
                net.eval()
                self.bundles[k] = (net, ck)
            else:
                b = joblib.load(path)
                if k == "xgb":
                    b["model"].set_params(n_jobs=1)
                    b["model"].get_booster().set_param({"nthread": 1})
                if k == "rf":
                    b["model"].n_jobs = 1
                self.bundles[k] = b
        if "wavlm" in keys:
            import torch
            from transformers import AutoFeatureExtractor, WavLMModel
            self.torch = torch
            if threads:
                torch.set_num_threads(threads)
            fe = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
            self.wavlm = (WavLMModel.from_pretrained(MODEL_NAME).eval(), bool(fe.do_normalize))
        self.ref_rms = self._reference_rms(out_dir) if level_match else None
        if self.ref_rms:
            print(f"Level matching on (reference speech RMS = {self.ref_rms:.4f})")

    @staticmethod
    def _reference_rms(out_dir):
        cache = Path(out_dir) / "cache" / "demo_ref_rms.json"
        if cache.exists():
            return json.load(open(cache))["ref_rms"]
        try:
            df = pd.read_csv(Path(out_dir) / "metadata.csv")
            paths = df.path.sample(min(60, len(df)), random_state=42)
            vals = []
            for p in paths:
                y = s2.load_and_trim(p)
                vals.append(np.sqrt(np.mean(y ** 2)))
            ref = float(np.median(vals))
            json.dump({"ref_rms": ref}, open(cache, "w"))
            return ref
        except Exception as e:                       # dataset not available on this machine
            print(f"[warning] level matching disabled: {e}")
            return None

    # ------------------------------------------------------------ preprocessing
    def prepare(self, y, sr, min_rms):
        y = np.asarray(y, dtype=np.float32)
        y22 = librosa.resample(y, orig_sr=sr, target_sr=s2.SR) if sr != s2.SR else y
        yt, _ = librosa.effects.trim(y22, top_db=s2.TOP_DB)
        rms = float(np.sqrt(np.mean(yt ** 2))) if len(yt) else 0.0
        if len(yt) < 0.4 * s2.SR or rms < min_rms:
            return None, rms
        gain = (self.ref_rms / rms) if self.ref_rms else 1.0
        y22 = np.clip(y22 * gain, -1.0, 1.0)
        y16 = librosa.resample(y22, orig_sr=s2.SR, target_sr=SR16)
        return (y22, y16), rms

    # --------------------------------------------------------------- inference
    def classify(self, y22, y16):
        out = {}
        yt = s2.pad_truncate(librosa.effects.trim(y22, top_db=s2.TOP_DB)[0]).astype(np.float32)
        a_keys = [k for k in self.keys if k in ("xgb", "svm", "rf", "nb")]
        if a_keys:
            t0 = time.perf_counter()
            feats = s2.aggregate(s2.frame_features(yt)[0])[None]
            t_feat = time.perf_counter() - t0
            for k in a_keys:
                b = self.bundles[k]
                t0 = time.perf_counter()
                Z = transform_A(b, feats)
                probs = b["model"].predict_proba(Z)[0] if hasattr(b["model"], "predict_proba") else None
                label = int(np.argmax(probs)) if probs is not None else int(b["model"].predict(Z)[0])
                out[k] = (label, probs, 1000 * (t_feat + time.perf_counter() - t0))
        if "cnn" in self.keys:
            net, ck = self.bundles["cnn"]
            t0 = time.perf_counter()
            lm = s2.log_mel(yt).astype(np.float32)
            x = (lm - ck["mean"][:, None]) / ck["std"][:, None]
            with self.torch.no_grad():
                logits = net(self.torch.from_numpy(x)[None, None])[0].numpy()
            probs = softmax(logits)
            out["cnn"] = (int(np.argmax(probs)), probs, 1000 * (time.perf_counter() - t0))
        if "wavlm" in self.keys:
            model, do_norm = self.wavlm
            b = self.bundles["wavlm"]
            t0 = time.perf_counter()
            yw = librosa.effects.trim(y16, top_db=TOP_DB)[0][:N16]
            nv = len(yw)
            if do_norm:
                yw = (yw - yw.mean()) / np.sqrt(yw.var() + 1e-7)
            yw = np.pad(yw, (0, N16 - nv)).astype(np.float32)
            with self.torch.no_grad():
                hs = model(self.torch.from_numpy(yw)[None], output_hidden_states=True).hidden_states
            H = self.torch.stack(hs, dim=1)[0]                       # (layers, T, D)
            seg = H[:, :valid_frames(nv, H.shape[1])]
            m, s = seg.mean(1).numpy(), seg.std(1, unbiased=False).numpy()
            z = np.concatenate([m[b["layer"]], s[b["layer"]]])[None]
            probs = b["model"].predict_proba(b["scaler"].transform(z))[0]
            out["wavlm"] = (int(np.argmax(probs)), probs, 1000 * (time.perf_counter() - t0))
        return out

    def warmup(self):
        """One dummy pass so that the reported latencies exclude one-time start-up costs."""
        rng = np.random.default_rng(0)
        y22 = (0.1 * rng.normal(size=s2.N_SAMPLES)).astype(np.float32)
        self.classify(y22, librosa.resample(y22, orig_sr=s2.SR, target_sr=SR16))

    def show(self, out, rms):
        print(f"\n--- speech level (RMS) {rms:.4f} ---")
        for k in self.keys:
            label, probs, ms = out[k]
            name = MODEL_FILES[k][0]
            if probs is None:
                print(f"{name:<16} {EMOTIONS[label]:<10} (no probabilities)           {ms:6.0f} ms")
            else:
                top = np.argsort(-probs)[:3]
                rest = ", ".join(f"{EMOTIONS[i]} {probs[i]:.2f}" for i in top[1:])
                print(f"{name:<16} {EMOTIONS[top[0]]:<10} {probs[top[0]]:.2f}   ({rest})   {ms:6.0f} ms")
        main = "wavlm" if "wavlm" in out and out["wavlm"][1] is not None else None
        if main:
            p = out[main][1]
            print("\nWavLM+LR probabilities")
            for i in np.argsort(-p):
                print(f"  {EMOTIONS[i]:<10} {'#' * int(round(40 * p[i])):<40} {p[i]:.2f}")


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="./outputs")
    ap.add_argument("--fold", type=int, default=0, help="which saved repeat-0 fold models to use (0-5)")
    ap.add_argument("--models", nargs="+", default=["wavlm", "xgb", "cnn"], choices=list(MODEL_FILES))
    ap.add_argument("--mode", choices=["ptt", "live"], default="ptt")
    ap.add_argument("--wav", default=None, help="classify this WAV file instead of using the microphone")
    ap.add_argument("--device", type=int, default=None, help="input device index (see --list_devices)")
    ap.add_argument("--list_devices", action="store_true")
    ap.add_argument("--hop", type=float, default=1.5, help="live mode: seconds between predictions")
    ap.add_argument("--min_rms", type=float, default=0.005, help="speech RMS below this is treated as silence")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--no_level_match", action="store_true")
    args = ap.parse_args()

    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return

    clf = Classifier(args.out_dir, args.fold, args.models, args.threads, not args.no_level_match)
    print(f"Loaded models: {[MODEL_FILES[k][0] for k in args.models]} (fold {args.fold}); warming up ...")
    clf.warmup()

    if args.wav:
        y, sr = librosa.load(args.wav, sr=None, mono=True)
        prep, rms = clf.prepare(y, sr, args.min_rms)
        if prep is None:
            print(f"No speech detected (RMS {rms:.4f}).")
            return
        clf.show(clf.classify(*prep), rms)
        return

    import sounddevice as sd
    dev = sd.query_devices(args.device if args.device is not None else sd.default.device[0], "input")
    sr = int(dev["default_samplerate"])
    print(f"Microphone: {dev['name']} at {sr} Hz")
    n = int(WINDOW_S * sr)

    if args.mode == "ptt":
        print("Press Enter, then speak for 3 seconds with the emotion you want to express. Ctrl+C to quit.")
        while True:
            input("\n[Enter] to record ... ")
            print("Recording ...", flush=True)
            rec = sd.rec(n, samplerate=sr, channels=1, dtype="float32", device=args.device)
            sd.wait()
            prep, rms = clf.prepare(rec[:, 0], sr, args.min_rms)
            if prep is None:
                print(f"No speech detected (RMS {rms:.4f}). Speak closer to the microphone.")
                continue
            clf.show(clf.classify(*prep), rms)
    else:
        import collections
        buf = collections.deque(maxlen=n)

        def callback(indata, frames, t, status):
            buf.extend(indata[:, 0])

        print("Live mode: speak naturally; a prediction is made every "
              f"{args.hop:.1f} s from the last 3 s. Ctrl+C to quit.")
        with sd.InputStream(samplerate=sr, channels=1, dtype="float32", callback=callback, device=args.device):
            while True:
                time.sleep(args.hop)
                if len(buf) < n:
                    continue
                prep, rms = clf.prepare(np.array(buf), sr, args.min_rms)
                if prep is None:
                    print(f"\n(silence, RMS {rms:.4f})")
                    continue
                clf.show(clf.classify(*prep), rms)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
