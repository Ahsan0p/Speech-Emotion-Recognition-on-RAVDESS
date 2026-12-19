# CS-272 CEP: Speaker-Independent Speech Emotion Recognition on RAVDESS

Code for the report *Speaker-Independent Speech Emotion Recognition on RAVDESS: Handcrafted Features, a CNN-BiLSTM, and Frozen WavLM Embeddings Compared on Accuracy, Noise Robustness, and Latency*.

All scripts read and write inside one working folder (`./outputs` in the commands below). All random components use seed 42; the three fold groupings use seeds 42, 43, and 44.

## Requirements

Python 3.11. Versions used in the report: NumPy 2.3.3, SciPy 1.17.1, pandas 3.0.2, scikit-learn 1.8.0, XGBoost 3.2.0, librosa 0.11.0, PyTorch 2.11.0, Transformers 5.27.1.

```
pip install numpy scipy pandas scikit-learn xgboost librosa soundfile joblib matplotlib torch transformers
pip install sounddevice      # only for the microphone demo
```

Data: RAVDESS speech, audio only (`Audio_Speech_Actors_01-24`), from https://zenodo.org/records/1188976. The song files are ignored automatically.

## Run order

| Step | Command | Purpose |
|---|---|---|
| 1 | `python ser_step1_data.py --data_root "<path to RAVDESS>" --out_dir ./outputs` | Metadata and speaker-independent folds (`metadata.csv`, `folds.json`) |
| 2 | `python ser_step2_features.py --out_dir ./outputs` | Preprocessing, augmentation, Track A and Track B features (about 3 minutes on 8 workers) |
| 3a | `python ser_step3_classical.py --out_dir ./outputs` | NB, SVM (MI-200), RF, XGBoost; 18 folds (about 72 minutes) |
| 3b | `python ser_step3_classical.py --out_dir ./outputs --select none --models svm --save_models 0` | SVM (all features), 18 folds |
| 3c | `python ser_step3_classical.py --out_dir ./outputs --aug 0 --models nb svm rf --save_models 0` | Ablation: no augmentation |
| 3d | `python ser_step3_classical.py --out_dir ./outputs --feature_set mfcc --models svm rf --save_models 0` | Ablation: MFCC-only features |
| 3e | `python ser_step3_classical.py --out_dir ./outputs --select none --models svm --repeats 1 --tag_suffix _models` | Saves the repeat-0 SVM (all features) models needed by steps 7 and the demo |
| 4 | `python ser_step4_cnn_bilstm.py --out_dir ./outputs` | CNN-BiLSTM, six folds (about 37 minutes) |
| 5a | `python ser_step5_wavlm.py --out_dir ./outputs --stage extract` | Frozen WavLM embeddings (downloads about 380 MB) |
| 5b | `python ser_step5_wavlm.py --out_dir ./outputs --stage head` | Layer selection and logistic-regression head, 18 folds |
| 6 | `python ser_step6_evaluate.py --out_dir ./outputs` | Tables, statistical tests, bootstrap, figures |
| 7a | `python ser_step7_wp2.py --out_dir ./outputs` | Window-noise robustness, latency, model size |
| 7b | `python ser_step7_wp2.py --out_dir ./outputs --noise_region speech --skip_latency` | Speech-only noise robustness (primary protocol) |
| 8 | `python ser_step8_noise_stats.py --out_dir ./outputs` | Paired tests for the noise experiment |

Step 7 first checks that re-evaluating each saved model on clean features reproduces the stored fold scores (maximum absolute difference 0.0000 in the reported run).

## Demo (live microphone)

```
python ser_demo.py --list_devices
python ser_demo.py --out_dir ./outputs                      # press Enter, speak for 3 s
python ser_demo.py --out_dir ./outputs --mode live          # continuous
python ser_demo.py --out_dir ./outputs --wav clip.wav       # classify a file
```

The demo uses the saved repeat-0 models of fold 0, which were trained on 20 RAVDESS actors. It is a qualitative demonstration, not a new experiment.

## Output locations

- `results/`: per-fold metrics (`*_folds.csv`), out-of-fold predictions (`*_preds.pkl`), noise results
- `tables/`: all tables of the report (CSV, and LaTeX for Tables II and III)
- `figures/`: all figures of the report
- `models/`: saved repeat-0 models
- `cache/`: cached features and embeddings (large; not needed for submission)
