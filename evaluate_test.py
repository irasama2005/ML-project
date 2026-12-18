"""Evaluate a trained RUL model on the official C-MAPSS test set.
Uses the last window of each test engine and the true RUL from RUL_FD00X.txt.
Run this ONCE, after all model/hyperparameter choices are final."""
import argparse
import numpy as np
import pandas as pd
import torch
from .data import read_cmapss, transform_sensors, make_last_windows
from .model import SensorEncoder, RULRegressor
from .metrics import regression_metrics

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test", required=True, help="e.g. data/test_FD001.txt")
    p.add_argument("--rul", required=True, help="e.g. data/RUL_FD001.txt")
    p.add_argument("--model", default="artifacts/rul_model.pt")
    args = p.parse_args()
    ckpt = torch.load(args.model, map_location="cpu")
    cols, window, cap = ckpt["sensor_cols"], ckpt["window"], ckpt.get("rul_cap")
    means, stds = pd.Series(ckpt["means"]), pd.Series(ckpt["stds"])
    test = transform_sensors(read_cmapss(args.test), cols, means, stds)  # train-fit stats
    X, units = make_last_windows(test, cols, window)
    y_true = pd.read_csv(args.rul, header=None).iloc[:, 0].to_numpy(dtype=float)
    # groupby sorts engines by id, matching the row order of the RUL file (engine 1..N).
    if len(y_true) != len(units):
        raise ValueError(f"RUL file has {len(y_true)} rows but test set has {len(units)} engines.")
    if cap is not None:
        y_true = np.minimum(y_true, cap)  # same target definition as training
    model = RULRegressor(SensorEncoder(len(cols)))
    model.load_state_dict(ckpt["model"]); model.eval()
    with torch.no_grad():
        y_pred = model(torch.as_tensor(X)).numpy()
    m = regression_metrics(y_true, y_pred)
    print(f"Test engines: {len(units)} | pretrained={ckpt.get('pretrained')} | RUL cap={cap}")
    print({k: round(v, 3) for k, v in m.items()})
if __name__ == "__main__":
    main()
