"""RUL regression; unit-wise validation split. Optionally starts from an SSL encoder."""
import argparse, os
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from .data import (read_cmapss, sensor_columns, fit_normalizer, transform_sensors,
                   add_rul_labels, make_windows, WindowDataset, split_units)
from .model import SensorEncoder, RULRegressor

def load_pretrained_encoder(encoder, path):
    """Load encoder weights from an SSL checkpoint.
    The SSL checkpoint stores keys as 'encoder.*' (and 'decoder.*'); strip the
    prefix so they match a bare SensorEncoder, and load strictly so a mismatch
    raises instead of silently training from scratch."""
    ckpt = torch.load(path, map_location="cpu")
    sd = {k[len("encoder."):]: v for k, v in ckpt["model"].items() if k.startswith("encoder.")}
    if not sd:
        raise ValueError(f"No 'encoder.*' weights found in {path}")
    encoder.load_state_dict(sd, strict=True)
    return ckpt

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--rul-cap", type=int, default=125,
                   help="Clip RUL targets at this value (0 = no cap).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pretrained", default="", help="SSL checkpoint; omit to train from scratch.")
    p.add_argument("--out", default="artifacts/rul_model.pt")
    args = p.parse_args()
    cap = args.rul_cap if args.rul_cap > 0 else None
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    raw = read_cmapss(args.data)
    train_raw, val_raw = split_units(raw, seed=args.seed)  # split BEFORE normalization
    ckpt = None
    if args.pretrained:
        ckpt = torch.load(args.pretrained, map_location="cpu")
        cols = ckpt["sensor_cols"]  # must match what the encoder was pretrained on
        if ckpt.get("window") != args.window:
            print(f"Note: SSL window={ckpt.get('window')} vs --window={args.window}")
    else:
        cols = sensor_columns(train_raw)
    means, stds = fit_normalizer(train_raw, cols)  # train engines only
    train_df = add_rul_labels(transform_sensors(train_raw, cols, means, stds), cap=cap)
    val_df = add_rul_labels(transform_sensors(val_raw, cols, means, stds), cap=cap)
    Xtr, ytr, _ = make_windows(train_df, cols, args.window)
    Xv, yv, _ = make_windows(val_df, cols, args.window)
    train_loader = DataLoader(WindowDataset(Xtr, ytr), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(WindowDataset(Xv, yv), batch_size=args.batch_size)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = SensorEncoder(len(cols))
    if args.pretrained:
        load_pretrained_encoder(encoder, args.pretrained)
        print(f"Loaded pretrained encoder from {args.pretrained}")
    else:
        print("Training from scratch (no pretrained encoder).")
    model = RULRegressor(encoder).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    best = float("inf")
    for epoch in range(1, args.epochs+1):
        model.train(); losses=[]
        for x, target in train_loader:
            x, target = x.to(device), target.to(device)
            pred = model(x); loss = nn.functional.mse_loss(pred, target)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            losses.append(loss.item())
        model.eval(); preds=[]; targets=[]
        with torch.no_grad():
            for x, target in val_loader:
                preds.extend(model(x.to(device)).cpu().numpy()); targets.extend(target.numpy())
        preds, targets = np.asarray(preds), np.asarray(targets)
        rmse = float(np.sqrt(np.mean((preds-targets)**2)))
        mae = float(np.mean(np.abs(preds-targets)))
        print(f"Epoch {epoch}/{args.epochs} train_MSE={np.mean(losses):.4f} val_RMSE={rmse:.3f} val_MAE={mae:.3f}")
        if rmse < best:
            best = rmse
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            torch.save({"model": model.state_dict(), "sensor_cols": cols, "means": means.to_dict(),
                        "stds": stds.to_dict(), "window": args.window, "rul_cap": cap,
                        "val_rmse": best, "pretrained": bool(args.pretrained)}, args.out)
    print(f"Best validation RMSE={best:.3f}; saved {args.out}")
if __name__ == "__main__":
    main()
