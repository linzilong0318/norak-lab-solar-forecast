from typing import Dict, Optional
import numpy as np


def calculate_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def calculate_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def calculate_wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Absolute Percentage Error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = float(np.sum(np.abs(y_true)))
    if denom == 0.0:
        return float("nan")
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def calculate_nrmse(y_true: np.ndarray, y_pred: np.ndarray, capacity: float) -> float:
    """Normalized RMSE divided by station capacity (or peak power)."""
    if capacity <= 0:
        raise ValueError("capacity must be > 0")
    return calculate_rmse(y_true, y_pred) / float(capacity)


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    capacity: Optional[float] = None,
    daytime_min_kw: Optional[float] = None,
) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if daytime_min_kw is not None:
        mask = y_true >= daytime_min_kw
        if np.any(mask):
            y_true = y_true[mask]
            y_pred = y_pred[mask]

    cap = capacity if capacity is not None else max(float(np.max(y_true)), 1e-6)
    return {
        "mae": calculate_mae(y_true, y_pred),
        "rmse": calculate_rmse(y_true, y_pred),
        "wape": calculate_wape(y_true, y_pred),
        "nrmse": calculate_nrmse(y_true, y_pred, cap),
    }
