from typing import Dict, List, Tuple
import pandas as pd

from src.evaluation.metrics import evaluate_predictions
from src.features.solar_features import add_lag_rolling_features, add_time_features


def build_baseline_dataset(
    df: pd.DataFrame,
    target_col: str = "active_power_kw",
    lag_steps: Tuple[int, ...] = (1, 2, 4, 8, 96, 192),
    rolling_windows: Tuple[int, ...] = (4, 12, 24),
) -> Tuple[pd.DataFrame, List[str]]:
    feat_df = add_time_features(df[[target_col]].dropna())
    feat_df = add_lag_rolling_features(
        feat_df,
        target_col=target_col,
        lag_steps=lag_steps,
        rolling_windows=rolling_windows,
    )
    feat_df = feat_df.dropna()
    feature_cols = [c for c in feat_df.columns if c != target_col]
    return feat_df, feature_cols


def train_lightgbm_baseline(
    df: pd.DataFrame,
    target_col: str = "active_power_kw",
    val_days: int = 30,
    lgb_params: Dict | None = None,
):
    import lightgbm as lgb

    feat_df, feature_cols = build_baseline_dataset(df, target_col=target_col)
    cutoff = feat_df.index.max() - pd.Timedelta(days=val_days)
    train_df = feat_df[feat_df.index < cutoff]
    val_df = feat_df[feat_df.index >= cutoff]

    params = dict(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    if lgb_params:
        params.update(lgb_params)

    model = lgb.LGBMRegressor(**params)
    model.fit(
        train_df[feature_cols],
        train_df[target_col],
        eval_set=[(val_df[feature_cols], val_df[target_col])],
    )

    preds = model.predict(val_df[feature_cols]).clip(min=0.0)
    capacity = float(feat_df[target_col].max())
    metrics = evaluate_predictions(
        val_df[target_col].values,
        preds,
        capacity=capacity,
        daytime_min_kw=0.05,
    )
    return model, val_df.assign(y_pred=preds), metrics
