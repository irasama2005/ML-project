"""Masked reconstruction self-supervised pretraining (training engines only)."""
import argparse, os
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from .data import (read_cmapss, sensor_columns, fit_normalizer, transform_sensors,
                   make_windows, WindowDataset, split_units)
from .model import MaskedReconstructionModel

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--mask-rate", type=float, default=.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="artifacts/ssl_pretrained.pt")
    args = p.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    raw = read_cmapss(args.data)
    # Same engine split as train_rul.py (same seed) -> validation engines are
    # never seen during pretraining.
    train_raw, _ = split_units(raw, seed=args.seed)
    cols = sensor_columns(train_raw)
    means, stds = fit_normalizer(train_raw, cols)
    df = transform_sensors(train_raw, cols, means, stds)
    X, _, _ = make_windows(df, cols, window=args.window)
    if len(X) == 0:
        raise ValueError("No windows created. Check dataset path/window length.")
    loader = DataLoader(WindowDataset(X), batch_size=args.batch_size, shuffle=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MaskedReconstructionModel(len(cols)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for epoch in range(1, args.epochs+1):
        model.train(); losses=[]
        for x in loader:
            x = x.to(device)
            mask = torch.rand_like(x) < args.mask_rate
            pred = model(x.masked_fill(mask, 0.0))
            loss = nn.functional.mse_loss(pred[mask], x[mask]) if mask.any() else nn.functional.mse_loss(pred, x)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); losses.append(loss.item())
        print(f"Epoch {epoch}/{args.epochs} masked_MSE={np.mean(losses):.5f}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"model": model.state_dict(), "sensor_cols": cols, "means": means.to_dict(),
                "stds": stds.to_dict(), "window": args.window}, args.out)
    print("Saved:", args.out)
if __name__ == "__main__":
    main()
