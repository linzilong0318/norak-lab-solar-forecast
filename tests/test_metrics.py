import numpy as np
from src.evaluation.metrics import calculate_mae, calculate_nrmse, calculate_rmse, calculate_wape, evaluate_predictions


def test_metrics_basic():
    y_true = np.array([0.0, 10.0, 20.0, 30.0])
    y_pred = np.array([0.0, 12.0, 18.0, 30.0])
    assert calculate_mae(y_true, y_pred) == 1.0
    assert abs(calculate_rmse(y_true, y_pred) - np.sqrt(2.0)) < 1e-6
    assert abs(calculate_wape(y_true, y_pred) - (4.0 / 60.0)) < 1e-6
    assert abs(calculate_nrmse(y_true, y_pred, capacity=100.0) - (np.sqrt(2.0) / 100.0)) < 1e-6


def test_evaluate_predictions_daytime_filter():
    y_true = np.array([0.0, 0.0, 10.0, 20.0])
    y_pred = np.array([1.0, 1.0, 10.0, 20.0])
    res = evaluate_predictions(y_true, y_pred, capacity=20.0, daytime_min_kw=0.05)
    assert res["mae"] == 0.0
    assert res["wape"] == 0.0
