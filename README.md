# Early Failure Prediction in Industrial Equipment
A master's research prototype using self-supervised learning on multivariate sensor time series.

## What this starter implements
- NASA C-MAPSS text-file loading
- Sensor normalization and fixed-length windows
- CNN–Transformer encoder
- Masked reconstruction pretraining
- RUL regression fine-tuning baseline
- MAE/RMSE evaluation helpers

This is a research starter, not a claim of proven performance. Run experiments and report measured results only. An anomaly does not automatically mean imminent failure.

## Setup
Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset
Download NASA C-MAPSS from NASA's Prognostics Data Repository. Put these files in `data/`:
- `train_FD001.txt`
- `test_FD001.txt`
- `RUL_FD001.txt`

Expected structure:
```
data/
  train_FD001.txt
  test_FD001.txt
  RUL_FD001.txt
```

## Run
From this directory:
```bash
# 1) Self-supervised pretraining (training engines only)
python -m src.train_ssl --data data/train_FD001.txt --epochs 10

# 2a) RUL fine-tuning from the pretrained encoder
python -m src.train_rul --data data/train_FD001.txt --epochs 10 --pretrained artifacts/ssl_pretrained.pt --out artifacts/rul_pretrained.pt

# 2b) Baseline: same model trained from scratch (omit --pretrained)
python -m src.train_rul --data data/train_FD001.txt --epochs 10 --out artifacts/rul_scratch.pt

# 3) Final test-set evaluation (run once, after all choices are fixed)
python -m src.evaluate_test --test data/test_FD001.txt --rul data/RUL_FD001.txt --model artifacts/rul_pretrained.pt
```

Use the same `--seed` for SSL and RUL training so both use the identical engine split. Compare 2a vs 2b over several seeds.

## Changes from the original starter
- **Fixed:** pretrained weights were silently never loaded (`encoder.` key-prefix mismatch + `strict=False`). Now stripped and loaded strictly.
- **Fixed:** README checkpoint name (`ssl_pretrained.pt`).
- **Fixed:** SSL pretraining now uses only training engines (same split as RUL training), so validation engines don't leak into pretraining; sensor columns are taken from the SSL checkpoint so shapes always match.
- **Added:** `src/evaluate_test.py` (official test set, last window per engine, NASA score).
- **Added:** `--rul-cap` (default 125; use 0 for raw RUL) and `--seed`.

These short runs are for pipeline testing only. For research results, tune settings, use engine-wise validation/test splits, compare baselines, and document metrics.

## Important research safeguards
- Split by engine/unit, not randomly by overlapping windows.
- Fit normalization only on training data, then apply the same parameters to validation/test.
- Do not use test data to choose thresholds or hyperparameters.
- C-MAPSS RUL labels are derived for training engines; test RUL targets are supplied separately in `RUL_FD001.txt`.
- Evaluate early-warning lead time and false alarms separately from RUL error.
