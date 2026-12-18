"""C-MAPSS data loading and per-engine window creation."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

COLUMNS = ["unit", "cycle", "setting1", "setting2", "setting3"] + [f"s{i}" for i in range(1, 22)]

def read_cmapss(path):
    df = pd.read_csv(path, sep=r"\s+", header=None).dropna(axis=1, how="all")
    df.columns = COLUMNS[:df.shape[1]]
    return df

def add_rul_labels(df, cap=None):
    """RUL = cycles remaining until the engine's last recorded cycle.
    If cap is given, RUL is clipped at that value (common practice: 125)."""
    out = df.copy()
    max_cycle = out.groupby("unit")["cycle"].max()
    out["rul"] = out["unit"].map(max_cycle) - out["cycle"]
    if cap is not None:
        out["rul"] = out["rul"].clip(upper=cap)
    return out

def sensor_columns(df):
    cols = [c for c in df.columns if c.startswith("s")]
    return [c for c in cols if df[c].nunique() > 1]

def split_units(df, val_frac=0.2, seed=42):
    """Engine-wise train/validation split. Shared by SSL and RUL training so
    validation engines never leak into pretraining."""
    units = np.array(sorted(df.unit.unique()))
    if len(units) < 3:
        raise ValueError("Need at least 3 engines for unit-wise train/validation split.")
    rng = np.random.default_rng(seed)
    rng.shuffle(units)
    val_units = set(units[:max(1, int(len(units) * val_frac))])
    train_raw = df[~df.unit.isin(val_units)].copy()
    val_raw = df[df.unit.isin(val_units)].copy()
    return train_raw, val_raw

def fit_normalizer(df, cols):
    means = df[cols].mean()
    stds = df[cols].std().replace(0, 1).fillna(1)
    return means, stds

def transform_sensors(df, cols, means, stds):
    out = df.copy()
    out[cols] = (out[cols] - means[cols]) / stds[cols]
    return out

def make_windows(df, cols, window=30, stride=1):
    xs, ys, units = [], [], []
    for unit, group in df.groupby("unit"):
        group = group.sort_values("cycle")
        values = group[cols].to_numpy(dtype=np.float32)
        rul = group["rul"].to_numpy(dtype=np.float32) if "rul" in group else None
        for end in range(window, len(values) + 1, stride):
            xs.append(values[end-window:end])
            if rul is not None:
                ys.append(rul[end-1])
            units.append(int(unit))
    X = np.asarray(xs, dtype=np.float32)
    y = np.asarray(ys, dtype=np.float32) if ys else None
    return X, y, np.asarray(units)

def make_last_windows(df, cols, window=30):
    """One window per engine, ending at its last observed cycle (used for test
    evaluation). Engines shorter than `window` are left-padded by repeating
    their first row."""
    xs, units = [], []
    for unit, group in df.groupby("unit"):
        values = group.sort_values("cycle")[cols].to_numpy(dtype=np.float32)
        if len(values) < window:
            pad = np.repeat(values[:1], window - len(values), axis=0)
            values = np.concatenate([pad, values], axis=0)
        xs.append(values[-window:])
        units.append(int(unit))
    return np.asarray(xs, dtype=np.float32), np.asarray(units)

class WindowDataset(Dataset):
    def __init__(self, X, y=None):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = None if y is None else torch.as_tensor(y, dtype=torch.float32)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        if self.y is None:
            return self.X[idx]
        return self.X[idx], self.y[idx]
