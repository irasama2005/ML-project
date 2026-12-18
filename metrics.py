import numpy as np

def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {"MAE": float(np.mean(np.abs(y_true-y_pred))),
            "RMSE": float(np.sqrt(np.mean((y_true-y_pred)**2))),
            "NASA_score": nasa_score(y_true, y_pred)}

def nasa_score(y_true, y_pred):
    """Asymmetric C-MAPSS score: late predictions (pred > true) are penalized more."""
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))
