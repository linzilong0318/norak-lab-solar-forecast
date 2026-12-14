"""零泄漏统一训练与 OOF 交叉验证引擎（支持 24h 模型 M1/M2a/M2b/M3、多算法族与模型注册表）。

四大核心防泄漏与工程纪律：
1. **损失函数与考核指标解耦**：直接优化硬件标准化功率 :math:`y_{\\text{norm}} = P / C_{\\text{eff}}` 的等权 MSE
   （LightGBM ``regression`` / CatBoost ``RMSE`` / XGBoost ``reg:squarederror``），避免将可变业务分母硬编码进训练目标。
2. **折内历史段恒定容量标签**：训练折内部使用 :func:`compute_fold_train_segment_capacity` 计算段内恒定装机，
   去除 Channel A 早期滚窗爬坡噪声，且绝不触碰 ``date > train_end`` 的未来数据。
3. **纯时序内层早停 + 全量重训**：每个外层训练折取最后 15%（至少 14 个完整自然日）作内层验证确定 ``best_iteration``，
   再以 ``1.15 * best_iteration`` 在 100% 外层训练折上重训，兼顾无泄漏与最近季节样本利用率。
4. **严格因果验证还原**：外层验证折统一通过四步物理后处理（Channel A 因果装机 + 限电削顶 + 夜间强制归零）还原为 kW。
"""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from .capacity import compute_fold_train_segment_capacity
from .evaluation import (
    FoldSpec,
    evaluate_predictions,
    postprocess_power,
)

# 检查当前 LightGBM 版本是否支持新版 eval_X / eval_y（4.7+ 弃用 eval_set，同时向下兼容 Colab 旧版本）
_LGB_SUPPORTS_EVAL_XY = "eval_X" in inspect.signature(lgb.LGBMRegressor.fit).parameters

# 默认 LightGBM 稳健超参（注：macOS ARM 上单模型 n_jobs=1 比多线程竞争快约 3 倍）
DEFAULT_LGB_PARAMS: dict[str, Any] = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 60,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": 1,
    "verbose": -1,
}

# 默认 CatBoost 稳健超参（对称树 Oblivious Trees，对预报噪声与高阶类别交叉天然抗过拟合）
DEFAULT_CATBOOST_PARAMS: dict[str, Any] = {
    "loss_function": "RMSE",
    "eval_metric": "RMSE",
    "learning_rate": 0.04,
    "depth": 6,
    "l2_leaf_reg": 5.0,
    "random_strength": 1.0,
    "subsample": 0.8,
    "bootstrap_type": "Bernoulli",
    "random_seed": 42,
    "thread_count": -1,
    "verbose": False,
    "allow_writing_files": False,
}

# 默认 XGBoost (hist + 原生类别分裂) 稳健超参
DEFAULT_XGB_PARAMS: dict[str, Any] = {
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "tree_method": "hist",
    "enable_categorical": True,
    "max_cat_to_onehot": 4,
    "learning_rate": 0.03,
    "max_depth": 6,
    "min_child_weight": 60,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": 4,
}


def make_temporal_inner_split(
    dates: pd.Series,
    val_ratio: float = 0.15,
    min_val_days: int = 14,
) -> tuple[np.ndarray, np.ndarray]:
    """按完整日历日将训练折切分为严格时序的 ``(inner_train_mask, inner_val_mask)``。

    保证内层验证集的所有日期严格晚于内层训练集，且同一天不会同时出现在两边（对 T3 混合训练同样零泄漏）。
    """
    uniq_days = np.sort(pd.to_datetime(dates).unique())
    n_val = max(min_val_days, int(round(len(uniq_days) * val_ratio)))
    # 防止样本较少时内层验证占比超过 1/3
    n_val = min(n_val, max(1, len(uniq_days) // 3))
    cutoff = uniq_days[-n_val]
    d_arr = pd.to_datetime(dates).to_numpy()
    val_mask = d_arr >= cutoff
    tr_mask = ~val_mask
    return tr_mask, val_mask


def _detect_categorical_cols(df: pd.DataFrame) -> list[str]:
    """识别 DataFrame 中需要按类别特征处理的列名列表。"""
    cat_cols: list[str] = []
    for c in df.columns:
        dt = df[c].dtype
        if dt == "object" or str(dt) in ("string", "str") or isinstance(dt, pd.CategoricalDtype):
            cat_cols.append(c)
    return cat_cols


def _prepare_catboost_frame(df: pd.DataFrame, cat_cols: list[str]) -> pd.DataFrame:
    """将类别列统一转换为无缺失字符串，兼容 CatBoost 原生类别编码。"""
    out = df.copy()
    for c in cat_cols:
        s = out[c].astype("object").where(out[c].notna(), "__MISSING__")
        out[c] = s.astype(str)
    return out


def fit_predict_lgb_with_retrain(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    dates_tr: pd.Series,
    X_va: pd.DataFrame,
    params: dict[str, Any] | None = None,
    max_estimators: int = 2000,
    early_stopping_rounds: int = 50,
    retrain_scale: float = 1.15,
    sample_weight_tr: np.ndarray | None = None,
) -> tuple[np.ndarray, lgb.LGBMRegressor, int]:
    """使用“时序内层早停 -> 1.15× 树数全量重训”两阶段流程拟合 LightGBM 并输出验证集预测。

    Returns
    -------
    tuple[np.ndarray, lgb.LGBMRegressor, int]
        ``(预测数组, 全量重训后的模型对象, 最终树棵数)``。
    """
    p = {**DEFAULT_LGB_PARAMS, **(params or {})}
    # 单台逆变器早期小样本折（< 5000 行）自动放宽叶子最小样本数，避免欠拟合
    if len(X_tr) < 5000 and "min_child_samples" not in (params or {}):
        p["min_child_samples"] = 30

    in_tr_m, in_va_m = make_temporal_inner_split(dates_tr)
    if in_tr_m.sum() >= 100 and in_va_m.sum() >= 30:
        probe = lgb.LGBMRegressor(n_estimators=max_estimators, **p)
        callbacks = [lgb.early_stopping(early_stopping_rounds, verbose=False)]
        sw_in_tr = sample_weight_tr[in_tr_m] if sample_weight_tr is not None else None
        sw_in_va = sample_weight_tr[in_va_m] if sample_weight_tr is not None else None
        if _LGB_SUPPORTS_EVAL_XY:
            # LightGBM >= 4.7 新版无告警接口
            fit_kw: dict[str, Any] = {
                "eval_X": X_tr.iloc[in_va_m],
                "eval_y": y_tr[in_va_m],
                "callbacks": callbacks,
            }
            if sw_in_tr is not None:
                fit_kw["sample_weight"] = sw_in_tr
                fit_kw["eval_sample_weight"] = [sw_in_va]
            probe.fit(X_tr.iloc[in_tr_m], y_tr[in_tr_m], **fit_kw)
        else:
            # 向下兼容旧版 LightGBM（如部分 Colab 运行环境）
            fit_kw = {
                "eval_set": [(X_tr.iloc[in_va_m], y_tr[in_va_m])],
                "callbacks": callbacks,
            }
            if sw_in_tr is not None:
                fit_kw["sample_weight"] = sw_in_tr
                fit_kw["eval_sample_weight"] = [sw_in_va]
            probe.fit(X_tr.iloc[in_tr_m], y_tr[in_tr_m], **fit_kw)
        best_iter = int(getattr(probe, "best_iteration_", 300) or 300)
        # 样本量增加约 1/(1-0.15) ≈ 1.18 倍，按 1.15 倍温和放大树棵数
        final_iters = int(np.clip(round(best_iter * retrain_scale), 50, max_estimators))
    else:
        final_iters = 300

    model = lgb.LGBMRegressor(n_estimators=final_iters, **p)
    if sample_weight_tr is not None:
        model.fit(X_tr, y_tr, sample_weight=sample_weight_tr)
    else:
        model.fit(X_tr, y_tr)
    preds = np.asarray(model.predict(X_va), dtype="float64") if len(X_va) > 0 else np.empty(0, dtype="float64")
    return preds, model, final_iters


def fit_predict_catboost_with_retrain(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    dates_tr: pd.Series,
    X_va: pd.DataFrame,
    params: dict[str, Any] | None = None,
    max_estimators: int = 2500,
    early_stopping_rounds: int = 60,
    retrain_scale: float = 1.15,
    sample_weight_tr: np.ndarray | None = None,
) -> tuple[np.ndarray, Any, int]:
    """使用相同“时序内层早停 -> 1.15× 树数全量重训”范式拟合 CatBoostRegressor。"""
    from catboost import CatBoostRegressor, Pool

    p = {**DEFAULT_CATBOOST_PARAMS, **(params or {})}
    cat_cols = _detect_categorical_cols(X_tr)
    x_tr_cb = _prepare_catboost_frame(X_tr, cat_cols)
    x_va_cb = _prepare_catboost_frame(X_va, cat_cols)

    in_tr_m, in_va_m = make_temporal_inner_split(dates_tr)
    if in_tr_m.sum() >= 100 and in_va_m.sum() >= 30:
        sw_in_tr = sample_weight_tr[in_tr_m] if sample_weight_tr is not None else None
        sw_in_va = sample_weight_tr[in_va_m] if sample_weight_tr is not None else None
        tr_pool = Pool(x_tr_cb.iloc[in_tr_m], y_tr[in_tr_m], cat_features=cat_cols, weight=sw_in_tr)
        va_pool = Pool(x_tr_cb.iloc[in_va_m], y_tr[in_va_m], cat_features=cat_cols, weight=sw_in_va)
        probe = CatBoostRegressor(iterations=max_estimators, **p)
        probe.fit(
            tr_pool,
            eval_set=va_pool,
            early_stopping_rounds=early_stopping_rounds,
            use_best_model=True,
            verbose=False,
        )
        raw_best = probe.get_best_iteration()
        # CatBoost get_best_iteration() 为 0-based，需 +1 转为树棵数
        best_iter = (int(raw_best) + 1) if raw_best is not None and raw_best >= 0 else 400
        final_iters = int(np.clip(round(best_iter * retrain_scale), 50, max_estimators))
    else:
        final_iters = 400

    full_pool = Pool(x_tr_cb, y_tr, cat_features=cat_cols, weight=sample_weight_tr)
    model = CatBoostRegressor(iterations=final_iters, **p)
    model.fit(full_pool, verbose=False)
    if len(x_va_cb) > 0:
        va_pred_pool = Pool(x_va_cb, cat_features=cat_cols)
        preds = np.asarray(model.predict(va_pred_pool), dtype="float64")
    else:
        preds = np.empty(0, dtype="float64")
    return preds, model, final_iters


def fit_predict_xgb_with_retrain(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    dates_tr: pd.Series,
    X_va: pd.DataFrame,
    params: dict[str, Any] | None = None,
    max_estimators: int = 2000,
    early_stopping_rounds: int = 50,
    retrain_scale: float = 1.15,
    sample_weight_tr: np.ndarray | None = None,
) -> tuple[np.ndarray, Any, int]:
    """使用相同“时序内层早停 -> 1.15× 树数全量重训”范式拟合 XGBRegressor（hist + 原生类别分裂）。"""
    import xgboost as xgb

    p = {**DEFAULT_XGB_PARAMS, **(params or {})}
    if len(X_tr) < 5000 and "min_child_weight" not in (params or {}):
        p["min_child_weight"] = 30

    in_tr_m, in_va_m = make_temporal_inner_split(dates_tr)
    if in_tr_m.sum() >= 100 and in_va_m.sum() >= 30:
        sw_in_tr = sample_weight_tr[in_tr_m] if sample_weight_tr is not None else None
        sw_in_va = sample_weight_tr[in_va_m] if sample_weight_tr is not None else None
        probe = xgb.XGBRegressor(
            n_estimators=max_estimators,
            early_stopping_rounds=early_stopping_rounds,
            **p,
        )
        fit_kw: dict[str, Any] = {
            "eval_set": [(X_tr.iloc[in_va_m], y_tr[in_va_m])],
            "verbose": False,
        }
        if sw_in_tr is not None:
            fit_kw["sample_weight"] = sw_in_tr
            fit_kw["sample_weight_eval_set"] = [sw_in_va]
        probe.fit(X_tr.iloc[in_tr_m], y_tr[in_tr_m], **fit_kw)
        raw_best = getattr(probe, "best_iteration", None)
        # XGBoost best_iteration 为 0-based，需 +1 转为树棵数
        best_iter = (int(raw_best) + 1) if raw_best is not None and raw_best >= 0 else 300
        final_iters = int(np.clip(round(best_iter * retrain_scale), 50, max_estimators))
    else:
        final_iters = 300

    model = xgb.XGBRegressor(n_estimators=final_iters, **p)
    if sample_weight_tr is not None:
        model.fit(X_tr, y_tr, sample_weight=sample_weight_tr, verbose=False)
    else:
        model.fit(X_tr, y_tr, verbose=False)
    preds = np.asarray(model.predict(X_va), dtype="float64") if len(X_va) > 0 else np.empty(0, dtype="float64")
    return preds, model, final_iters


def fit_predict_gbdt_with_retrain(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    dates_tr: pd.Series,
    X_va: pd.DataFrame,
    backend: str = "lgb",
    params: dict[str, Any] | None = None,
    max_estimators: int = 2000,
    early_stopping_rounds: int = 50,
    retrain_scale: float = 1.15,
    sample_weight_tr: np.ndarray | None = None,
) -> tuple[np.ndarray, Any, int]:
    """统一分派 LightGBM / CatBoost / XGBoost 的两阶段无泄漏早停重训引擎。"""
    if backend == "lgb":
        return fit_predict_lgb_with_retrain(
            X_tr,
            y_tr,
            dates_tr,
            X_va,
            params=params,
            max_estimators=max_estimators,
            early_stopping_rounds=early_stopping_rounds,
            retrain_scale=retrain_scale,
            sample_weight_tr=sample_weight_tr,
        )
    if backend == "catboost":
        return fit_predict_catboost_with_retrain(
            X_tr,
            y_tr,
            dates_tr,
            X_va,
            params=params,
            max_estimators=max(max_estimators, 2500),
            early_stopping_rounds=max(early_stopping_rounds, 60),
            retrain_scale=retrain_scale,
            sample_weight_tr=sample_weight_tr,
        )
    if backend == "xgb":
        return fit_predict_xgb_with_retrain(
            X_tr,
            y_tr,
            dates_tr,
            X_va,
            params=params,
            max_estimators=max_estimators,
            early_stopping_rounds=early_stopping_rounds,
            retrain_scale=retrain_scale,
            sample_weight_tr=sample_weight_tr,
        )
    raise ValueError(f"不支持的算法后端 backend: {backend!r}，可选 lgb / catboost / xgb")


def _predict_with_backend(model: Any, X: pd.DataFrame, backend: str) -> np.ndarray:
    """使用指定后端模型对特征表推理并返回 float64 数组。"""
    if len(X) == 0:
        return np.empty(0, dtype="float64")
    if backend == "catboost":
        from catboost import Pool

        cat_cols = _detect_categorical_cols(X)
        x_cb = _prepare_catboost_frame(X, cat_cols)
        return np.asarray(model.predict(Pool(x_cb, cat_features=cat_cols)), dtype="float64")
    return np.asarray(model.predict(X), dtype="float64")


def build_mixed_weather_train_df(
    df_day0: pd.DataFrame,
    df_day1: pd.DataFrame,
    weight_day0: float = 1.0,
    weight_day1: float = 1.0,
) -> pd.DataFrame:
    """构造阶段 06 领域适配 ``T3`` 混合训练表（合并同一历史期的 Day-0 近端与 Day-1 预报样本）。

    防泄漏说明：
    - 保留真实 ``date`` 列；``make_temporal_inner_split`` 严格按日历日切分，因此同一天的 Day-0 与 Day-1
      副本必然同时落在内层训练集或内层验证集一侧，绝不跨折泄漏；
    - 仅取两表公共列并附加 ``_weather_source`` 与 ``_sample_weight``。
    """
    common_cols = [c for c in df_day1.columns if c in df_day0.columns]
    p0 = df_day0[common_cols].copy()
    p0["_weather_source"] = "day0"
    p0["_sample_weight"] = float(weight_day0)
    p1 = df_day1[common_cols].copy()
    p1["_weather_source"] = "day1"
    p1["_sample_weight"] = float(weight_day1)
    return pd.concat([p0, p1], ignore_index=True)


def _prepare_fold_train_target(
    tr_df: pd.DataFrame,
    daily_cap_df: pd.DataFrame | None,
    train_end: pd.Timestamp,
) -> pd.DataFrame:
    """在训练折内部计算干净的标准化功率标签 ``_y_train = active_power_kw / C_eff_segment``。

    当传入 ``daily_cap_df`` 时，调用 :func:`compute_fold_train_segment_capacity` 仅用 ``<= train_end`` 数据
    计算各拓扑段内恒定容量，消除折初装机爬坡噪声，且绝不泄露未来验证折信息。
    """
    out = tr_df.copy()
    if daily_cap_df is not None:
        seg_cap = compute_fold_train_segment_capacity(daily_cap_df, train_end)
        out = out.merge(seg_cap, on=["station_id", "date"], how="left")
        denom = out["c_eff_train_segment_kw"].fillna(out["c_eff_channel_a_kw"]).to_numpy(dtype="float64")
        y = out["active_power_kw"].to_numpy(dtype="float64") / np.maximum(denom, 1.0)
    else:
        y = out["power_norm"].to_numpy(dtype="float64")
    out["_y_train"] = y
    # 剔除极端非物理异常标签（超出 [0, 1.8]）
    out = out[np.isfinite(out["_y_train"]) & (out["_y_train"] >= 0.0) & (out["_y_train"] <= 1.8)].copy()
    return out


def _group_assignments(arch: str) -> dict[str, str]:
    """返回不同建模架构（``M1 / M2a / M2b / M3``）的逆变器分组映射字典。

    - ``M1``：7 台逆变器各自独立建模（7 个模型）；
    - ``M2a``：按楼顶 vs 停车场分 2 组建模；
    - ``M2b``：按机型与区域细分 4 组建模（楼顶120kW / 楼顶150kW / 停车场南 / 停车场北）；
    - ``M3``：全厂 7 台共享 1 个全局统一模型（通过 ``station_id / area_group / inverter_model`` 区分个体特征）。
    """
    if arch == "M3":
        return {}  # 全部逆变器归入统一分组 "ALL"
    if arch == "M2a":
        return {
            "楼顶-1号光伏": "rooftop",
            "楼顶-2号光伏": "rooftop",
            "楼顶-3号光伏": "rooftop",
            "停车场南-1号光伏": "parking",
            "停车场南-2号光伏": "parking",
            "停车场南-3号光伏": "parking",
            "停车场北-5号光伏": "parking",
        }
    if arch == "M2b":
        return {
            "楼顶-1号光伏": "rooftop_120kw",
            "楼顶-2号光伏": "rooftop_150kw",
            "楼顶-3号光伏": "rooftop_150kw",
            "停车场南-1号光伏": "parking_south",
            "停车场南-2号光伏": "parking_south",
            "停车场南-3号光伏": "parking_south",
            "停车场北-5号光伏": "parking_north",
        }
    if arch == "M1":
        return {}  # 按单台 station_id 逐一训练
    raise ValueError(f"不支持的模型架构 arch: {arch!r}，可选 M1 / M2a / M2b / M3")


def _align_categoricals(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    cols: list[str],
    extra_dfs: list[pd.DataFrame] | None = None,
    fixed_categories: dict[str, list[str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    """统一训练集、验证集（及可选扩展表）类别列的 ``CategoricalDtype`` 类别字典。

    避免 pandas 在 ``merge`` 或字符串读取后将 ``category`` 退化为 ``object/str`` 导致 LightGBM / XGBoost 报错，
    或因多表类别顺序不一致引发类别编码错位。
    """
    x_tr = tr_df[cols].copy()
    x_va = va_df[cols].copy()
    cat_categories: dict[str, list[str]] = {}
    all_frames = [x_tr, x_va] + ([d[cols] for d in extra_dfs] if extra_dfs else [])
    for c in cols:
        if (
            (fixed_categories is not None and c in fixed_categories)
            or x_tr[c].dtype == "object"
            or str(x_tr[c].dtype) in ("string", "str")
            or isinstance(x_tr[c].dtype, pd.CategoricalDtype)
        ):
            if fixed_categories is not None and c in fixed_categories:
                cats = list(fixed_categories[c])
            else:
                val_set: set[str] = set()
                for frm in all_frames:
                    if len(frm) > 0:
                        val_set.update(frm[c].dropna().astype(str).unique().tolist())
                cats = sorted(val_set)
            cat_categories[c] = cats
            cat_type = pd.CategoricalDtype(categories=cats)
            x_tr[c] = x_tr[c].astype(str).astype(cat_type)
            x_va[c] = x_va[c].astype(str).astype(cat_type)
    return x_tr, x_va, cat_categories


def _apply_categories(df: pd.DataFrame, cols: list[str], cat_categories: dict[str, list[str]]) -> pd.DataFrame:
    """将固定类别字典应用到推理特征表，保证编码顺序与训练时完全一致。"""
    x = df[cols].copy()
    for c, cats in cat_categories.items():
        if c in x.columns:
            x[c] = x[c].astype(str).astype(pd.CategoricalDtype(categories=cats))
    return x


def _summarize_cv_outputs(
    oof_list: list[pd.DataFrame],
    fold_metrics: list[dict[str, Any]],
    iter_counts: list[int],
    denominator_mode: str,
    daytime_elevation_deg: float,
    fit_time_sec: float = 0.0,
    pred_time_sec: float = 0.0,
) -> dict[str, Any]:
    """汇总 6 折 OOF 预测表、逐折指标表与整体/折均统计字典。"""
    oof_df = pd.concat(oof_list, ignore_index=True)
    fold_df = pd.DataFrame(fold_metrics)
    per_station, overall_summ = evaluate_predictions(
        oof_df,
        pred_col="pred_kw",
        denominator_mode=denominator_mode,
        daytime_elevation_deg=daytime_elevation_deg,
    )
    return {
        "oof_df": oof_df,
        "fold_df": fold_df,
        "per_station": per_station,
        "overall_oof_summary": overall_summ,
        "fold_mean_summary": {
            "acc_day_6f": float(fold_df["equal_acc_day_pct"].mean()),
            "acc_full_6f": float(fold_df["equal_acc_full_pct"].mean()),
            "acc_day_w_6f": float(fold_df["weighted_acc_day_pct"].mean()),
            "acc_day_eff_6f": float(fold_df["equal_acc_day_eff_pct"].mean()),
            "site_acc_day_6f": float(fold_df["site_acc_day_pct"].mean()),
            "site_acc_full_6f": float(fold_df["site_acc_full_pct"].mean()),
            "mae_day_kw": float(fold_df["mean_mae_day_kw"].mean()),
            "mean_iters": float(np.mean(iter_counts)) if iter_counts else 0.0,
            "fit_time_sec": float(fit_time_sec),
            "pred_time_sec": float(pred_time_sec),
        },
    }


def run_24h_cv(
    train_df_full: pd.DataFrame,
    val_df_full: pd.DataFrame,
    feature_cols: list[str],
    folds: list[FoldSpec],
    arch: str = "M3",
    daily_cap_df: pd.DataFrame | None = None,
    lgb_params: dict[str, Any] | None = None,
    backend: str = "lgb",
    model_params: dict[str, Any] | None = None,
    denominator_mode: str = "rated_kw",
    daytime_elevation_deg: float = 0.0,
    upper_ratio: float = 1.15,
    return_models: bool = False,
    extra_val_dfs: dict[str, pd.DataFrame] | None = None,
    sample_weight_col: str | None = None,
    max_estimators: int = 2000,
    early_stopping_rounds: int = 50,
    retrain_scale: float = 1.15,
) -> dict[str, Any]:
    """执行 24h 模型的时间扩展窗口交叉验证（支持 M1/M2a/M2b/M3、多算法后端及跨天气源训练/验证）。

    支持 ``train_df_full`` 与 ``val_df_full`` 指向不同天气数据源（例如阶段 06 的 ``T1 Day-0 训练 -> Day-1 验证``
    或 ``T3 混合训练 -> Day-1 验证`` 策略对比实验），并通过 ``extra_val_dfs`` 用同一套已训练折模型同步评测
    辅助验证集（如 ``Day-0`` 近端表现），避免重复训练。
    """
    gmap = _group_assignments(arch)
    # 单站独立模型 M1 下，station_id / area_group / inverter_model 为常量列，自动剔除
    use_cols = [c for c in feature_cols if not (arch == "M1" and c in ("station_id", "area_group", "inverter_model"))]
    active_params = model_params if model_params is not None else lgb_params

    oof_list: list[pd.DataFrame] = []
    fold_metrics: list[dict[str, Any]] = []
    fitted_models: dict[tuple[str, str], Any] = {}
    iter_counts: list[int] = []
    fit_time_sec = 0.0
    pred_time_sec = 0.0

    extra_names = list(extra_val_dfs.keys()) if extra_val_dfs else []
    extra_oof_lists: dict[str, list[pd.DataFrame]] = {k: [] for k in extra_names}
    extra_fold_metrics: dict[str, list[dict[str, Any]]] = {k: [] for k in extra_names}

    for f in folds:
        # 训练集仅取干净白天样本（is_valid_train & ~is_night），防止夜间 0 点和限电/故障样本污染拟合
        tr_raw = train_df_full[
            (train_df_full["date"] <= f.train_end)
            & train_df_full["is_valid_train"]
            & (~train_df_full["is_night"])
        ]
        tr = _prepare_fold_train_target(tr_raw, daily_cap_df, f.train_end)

        # 验证集取完整净评估样本（含白天与夜间，包含限电正常发电日，仅排除故障与缺测）
        va = val_df_full[
            (val_df_full["date"] >= f.val_start)
            & (val_df_full["date"] <= f.val_end)
            & val_df_full["is_valid_eval_net"]
        ].copy()

        extra_vas: dict[str, pd.DataFrame] = {}
        extra_yn_preds: dict[str, np.ndarray] = {}
        extra_day_masks: dict[str, np.ndarray] = {}
        for ename in extra_names:
            edf = extra_val_dfs[ename]  # type: ignore[index]
            eva = edf[
                (edf["date"] >= f.val_start)
                & (edf["date"] <= f.val_end)
                & edf["is_valid_eval_net"]
            ].copy()
            extra_vas[ename] = eva
            extra_day_masks[ename] = ~eva["is_night"].to_numpy(dtype=bool)
            extra_yn_preds[ename] = np.zeros(len(eva), dtype="float64")

        # 仅对验证集白天行调用树模型，夜间行通过后处理严格归零
        day_va_mask = ~va["is_night"].to_numpy(dtype=bool)
        y_norm_pred = np.zeros(len(va), dtype="float64")

        if arch == "M3":
            groups_va = {"ALL": np.where(day_va_mask)[0]}
            groups_tr = {"ALL": tr}
            extra_groups_va = {ename: {"ALL": np.where(extra_day_masks[ename])[0]} for ename in extra_names}
        elif arch == "M1":
            all_sts = sorted(va["station_id"].unique())
            groups_va = {
                st: np.where(day_va_mask & (va["station_id"].to_numpy() == st))[0]
                for st in all_sts
            }
            groups_tr = {st: tr[tr["station_id"] == st] for st in groups_va}
            extra_groups_va = {
                ename: {
                    st: np.where(extra_day_masks[ename] & (extra_vas[ename]["station_id"].to_numpy() == st))[0]
                    for st in all_sts
                }
                for ename in extra_names
            }
        else:
            va_grp = va["station_id"].map(gmap).to_numpy()
            tr_grp = tr["station_id"].map(gmap)
            uniq_g = sorted(set(gmap.values()))
            groups_va = {g: np.where(day_va_mask & (va_grp == g))[0] for g in uniq_g}
            groups_tr = {g: tr[tr_grp == g] for g in uniq_g}
            extra_groups_va = {
                ename: {
                    g: np.where(extra_day_masks[ename] & (extra_vas[ename]["station_id"].map(gmap).to_numpy() == g))[0]
                    for g in uniq_g
                }
                for ename in extra_names
            }

        for gname, va_pos in groups_va.items():
            if len(va_pos) == 0:
                continue
            tr_g = groups_tr[gname]
            if len(tr_g) < 50:
                # 冷启动保护：若单站/分组在早期折中样本不足 50 条，自动回退借用全厂样本池
                tr_g = tr
            extra_slices = [
                extra_vas[ename].iloc[extra_groups_va[ename][gname]]
                for ename in extra_names
                if len(extra_groups_va[ename][gname]) > 0
            ]
            x_tr_g, x_va_g, cat_cats = _align_categoricals(
                tr_g, va.iloc[va_pos], use_cols, extra_dfs=extra_slices
            )
            sw_tr = (
                tr_g[sample_weight_col].to_numpy(dtype="float64")
                if sample_weight_col is not None and sample_weight_col in tr_g.columns
                else None
            )

            t0 = time.perf_counter()
            preds_g, mdl_g, n_it = fit_predict_gbdt_with_retrain(
                x_tr_g,
                tr_g["_y_train"].to_numpy(dtype="float64"),
                tr_g["date"],
                x_va_g,
                backend=backend,
                params=active_params,
                max_estimators=max_estimators,
                early_stopping_rounds=early_stopping_rounds,
                retrain_scale=retrain_scale,
                sample_weight_tr=sw_tr,
            )
            fit_time_sec += time.perf_counter() - t0

            tp0 = time.perf_counter()
            # 单独测一次验证集纯推理耗时，用于算法族运维延迟横向对比
            _ = _predict_with_backend(mdl_g, x_va_g, backend)
            pred_time_sec += time.perf_counter() - tp0

            y_norm_pred[va_pos] = preds_g
            iter_counts.append(n_it)
            if return_models:
                fitted_models[(f.name, gname)] = mdl_g

            for ename in extra_names:
                epos = extra_groups_va[ename][gname]
                if len(epos) > 0:
                    x_eva_g = _apply_categories(extra_vas[ename].iloc[epos], use_cols, cat_cats)
                    extra_yn_preds[ename][epos] = _predict_with_backend(mdl_g, x_eva_g, backend)

        va["y_norm_pred"] = y_norm_pred.astype("float32")
        va["pred_kw"] = postprocess_power(
            y_norm_pred,
            va["c_eff_channel_a_kw"],
            va["p_clip_channel_a_kw"],
            va["rated_kw"],
            va["solar_elevation"],
            daytime_elevation_deg=daytime_elevation_deg,
            upper_ratio=upper_ratio,
        ).astype("float32")
        va["fold"] = f.name

        _, summ = evaluate_predictions(
            va,
            pred_col="pred_kw",
            denominator_mode=denominator_mode,
            daytime_elevation_deg=daytime_elevation_deg,
        )
        assert summ["min_night_zero_pct"] == 100.0, f"验证折 {f.name} 出现夜间非零预测！"
        fold_metrics.append({"fold": f.name, "arch": arch, "backend": backend, **summ})
        oof_list.append(va)

        for ename in extra_names:
            eva = extra_vas[ename]
            eyn = extra_yn_preds[ename]
            eva["y_norm_pred"] = eyn.astype("float32")
            eva["pred_kw"] = postprocess_power(
                eyn,
                eva["c_eff_channel_a_kw"],
                eva["p_clip_channel_a_kw"],
                eva["rated_kw"],
                eva["solar_elevation"],
                daytime_elevation_deg=daytime_elevation_deg,
                upper_ratio=upper_ratio,
            ).astype("float32")
            eva["fold"] = f.name
            _, esumm = evaluate_predictions(
                eva,
                pred_col="pred_kw",
                denominator_mode=denominator_mode,
                daytime_elevation_deg=daytime_elevation_deg,
            )
            assert esumm["min_night_zero_pct"] == 100.0, f"辅助验证折 {ename}/{f.name} 出现夜间非零预测！"
            extra_fold_metrics[ename].append({"fold": f.name, "arch": arch, "backend": backend, **esumm})
            extra_oof_lists[ename].append(eva)

    res = _summarize_cv_outputs(
        oof_list=oof_list,
        fold_metrics=fold_metrics,
        iter_counts=iter_counts,
        denominator_mode=denominator_mode,
        daytime_elevation_deg=daytime_elevation_deg,
        fit_time_sec=fit_time_sec,
        pred_time_sec=pred_time_sec,
    )
    res["models"] = fitted_models
    if extra_names:
        res["extra_oof"] = {
            ename: _summarize_cv_outputs(
                oof_list=extra_oof_lists[ename],
                fold_metrics=extra_fold_metrics[ename],
                iter_counts=iter_counts,
                denominator_mode=denominator_mode,
                daytime_elevation_deg=daytime_elevation_deg,
            )
            for ename in extra_names
        }
    return res


def evaluate_oof_blend(
    oof_dfs: list[pd.DataFrame],
    weights: list[float],
    denominator_mode: str = "rated_kw",
    daytime_elevation_deg: float = 0.0,
    upper_ratio: float = 1.15,
) -> dict[str, Any]:
    """在标准化功率空间 ``y_norm_pred`` 加权融合多组 OOF 预测，再走统一四步物理后处理评测。

    必须在 ``y_norm_pred`` 空间而非 ``pred_kw`` 空间融合，以确保限电削顶与铭牌上限保护严格一致。
    """
    if len(oof_dfs) != len(weights) or len(oof_dfs) == 0:
        raise ValueError("oof_dfs 与 weights 长度必须相等且非空")
    w_arr = np.asarray(weights, dtype="float64")
    if not np.isclose(w_arr.sum(), 1.0, atol=1e-6):
        w_arr = w_arr / w_arr.sum()

    key_cols = ["fold", "station_id", "timestamp"]
    base = oof_dfs[0].sort_values(key_cols).reset_index(drop=True).copy()
    yn_blend = np.zeros(len(base), dtype="float64")
    for df_i, w_i in zip(oof_dfs, w_arr):
        aligned = df_i.sort_values(key_cols).reset_index(drop=True)
        if len(aligned) != len(base) or not (aligned["timestamp"].to_numpy() == base["timestamp"].to_numpy()).all():
            raise ValueError("参与融合的 OOF 表主键 (fold, station_id, timestamp) 未完全对齐")
        yn_blend += w_i * aligned["y_norm_pred"].to_numpy(dtype="float64")

    base["y_norm_pred"] = yn_blend.astype("float32")
    base["pred_kw"] = postprocess_power(
        yn_blend,
        base["c_eff_channel_a_kw"],
        base["p_clip_channel_a_kw"],
        base["rated_kw"],
        base["solar_elevation"],
        daytime_elevation_deg=daytime_elevation_deg,
        upper_ratio=upper_ratio,
    ).astype("float32")

    fold_metrics = []
    for fname, fgrp in base.groupby("fold", sort=False):
        _, summ = evaluate_predictions(
            fgrp,
            pred_col="pred_kw",
            denominator_mode=denominator_mode,
            daytime_elevation_deg=daytime_elevation_deg,
        )
        assert summ["min_night_zero_pct"] == 100.0
        fold_metrics.append({"fold": fname, "arch": "blend", **summ})

    return _summarize_cv_outputs(
        oof_list=[base],
        fold_metrics=fold_metrics,
        iter_counts=[],
        denominator_mode=denominator_mode,
        daytime_elevation_deg=daytime_elevation_deg,
    )


def train_production_24h_model(
    train_df_full: pd.DataFrame,
    feature_cols: list[str],
    train_end: str | pd.Timestamp,
    components: list[dict[str, Any]],
    arch: str = "M3",
    daily_cap_df: pd.DataFrame | None = None,
    weather_strategy: str = "T2",
    sample_weight_col: str | None = None,
    daytime_elevation_deg: float = 0.0,
    upper_ratio: float = 1.15,
    max_estimators: int = 2000,
    early_stopping_rounds: int = 50,
    retrain_scale: float = 1.15,
) -> dict[str, Any]:
    """按严格截止日 ``train_end``（如 2026-10-25，绝不触碰 36 天 Holdout）训练可注册的 24h 生产模型包。

    Parameters
    ----------
    components : list[dict[str, Any]]
        模型组件列表，例如 ``[{"name": "lgb", "backend": "lgb", "weight": 0.5, "params": {...}}, ...]``。
    """
    t_end = pd.Timestamp(train_end).normalize()
    gmap = _group_assignments(arch)
    use_cols = [c for c in feature_cols if not (arch == "M1" and c in ("station_id", "area_group", "inverter_model"))]

    tr_raw = train_df_full[
        (train_df_full["date"] <= t_end)
        & train_df_full["is_valid_train"]
        & (~train_df_full["is_night"])
    ]
    tr = _prepare_fold_train_target(tr_raw, daily_cap_df, t_end)

    if arch == "M3":
        groups_tr = {"ALL": tr}
    elif arch == "M1":
        groups_tr = {st: tr[tr["station_id"] == st] for st in sorted(tr["station_id"].unique())}
    else:
        tr_grp = tr["station_id"].map(gmap)
        groups_tr = {g: tr[tr_grp == g] for g in sorted(set(gmap.values()))}

    # 从全量训练表提取固定类别字典，保证推理编码与训练完全一致
    cat_categories: dict[str, list[str]] = {}
    for c in use_cols:
        dt = tr[c].dtype
        if dt == "object" or str(dt) in ("string", "str") or isinstance(dt, pd.CategoricalDtype):
            cat_categories[c] = sorted(tr[c].dropna().astype(str).unique().tolist())

    fitted_components: list[dict[str, Any]] = []
    w_sum = sum(float(c.get("weight", 1.0)) for c in components)
    for comp in components:
        cname = str(comp["name"])
        backend = str(comp["backend"])
        weight = float(comp.get("weight", 1.0)) / w_sum
        params = dict(comp.get("params") or {})
        comp_models: dict[str, Any] = {}
        comp_iters: dict[str, int] = {}

        for gname, tr_g in groups_tr.items():
            if len(tr_g) < 50:
                tr_g = tr
            x_tr_g = _apply_categories(tr_g, use_cols, cat_categories)
            empty_va = x_tr_g.iloc[:0].copy()
            sw_tr = (
                tr_g[sample_weight_col].to_numpy(dtype="float64")
                if sample_weight_col is not None and sample_weight_col in tr_g.columns
                else None
            )
            _, mdl_g, n_it = fit_predict_gbdt_with_retrain(
                x_tr_g,
                tr_g["_y_train"].to_numpy(dtype="float64"),
                tr_g["date"],
                empty_va,
                backend=backend,
                params=params,
                max_estimators=max_estimators,
                early_stopping_rounds=early_stopping_rounds,
                retrain_scale=retrain_scale,
                sample_weight_tr=sw_tr,
            )
            comp_models[gname] = mdl_g
            comp_iters[gname] = int(n_it)

        fitted_components.append(
            {
                "name": cname,
                "backend": backend,
                "weight": weight,
                "params": params,
                "final_iters": comp_iters,
                "models": comp_models,
            }
        )

    return {
        "arch": arch,
        "group_map": gmap,
        "weather_strategy": weather_strategy,
        "train_end": str(t_end.date()),
        "n_train_rows": int(len(tr)),
        "feature_cols": list(use_cols),
        "categorical_cols": list(cat_categories.keys()),
        "cat_categories": cat_categories,
        "postprocess": {
            "daytime_elevation_deg": float(daytime_elevation_deg),
            "upper_ratio": float(upper_ratio),
        },
        "required_online_ec_hres_fields": ["ssrd", "tcc", "t2m", "ws10m"],
        "components": fitted_components,
    }


def predict_24h_bundle(
    bundle: dict[str, Any],
    df: pd.DataFrame,
    apply_postprocess: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """使用训练或加载的 24h 模型包执行批量推理，返回 ``(y_norm_pred, pred_kw)``。"""
    arch = bundle["arch"]
    gmap = bundle.get("group_map", {})
    use_cols = bundle["feature_cols"]
    cat_categories = bundle["cat_categories"]

    day_mask = ~df["is_night"].to_numpy(dtype=bool) if "is_night" in df.columns else (df["solar_elevation"].to_numpy(dtype="float64") > bundle["postprocess"]["daytime_elevation_deg"])
    y_norm_total = np.zeros(len(df), dtype="float64")

    if arch == "M3":
        groups_va = {"ALL": np.where(day_mask)[0]}
    elif arch == "M1":
        groups_va = {
            st: np.where(day_mask & (df["station_id"].to_numpy() == st))[0]
            for st in sorted(df["station_id"].unique())
        }
    else:
        va_grp = df["station_id"].map(gmap).to_numpy()
        groups_va = {g: np.where(day_mask & (va_grp == g))[0] for g in sorted(set(gmap.values()))}

    for comp in bundle["components"]:
        backend = comp["backend"]
        weight = float(comp["weight"])
        comp_models = comp["models"]
        yn_c = np.zeros(len(df), dtype="float64")
        for gname, pos in groups_va.items():
            if len(pos) == 0:
                continue
            mdl = comp_models[gname]
            x_g = _apply_categories(df.iloc[pos], use_cols, cat_categories)
            yn_c[pos] = _predict_with_backend(mdl, x_g, backend)
        y_norm_total += weight * yn_c

    if not apply_postprocess:
        return y_norm_total, None

    c_eff = (
        df["c_eff_eval_kw"]
        if "c_eff_eval_kw" in df.columns
        else (df["c_eff_issue_causal_kw"] if "c_eff_issue_causal_kw" in df.columns else df["c_eff_channel_a_kw"])
    )
    p_clip = (
        df["p_clip_eval_kw"]
        if "p_clip_eval_kw" in df.columns
        else (df["p_clip_issue_causal_kw"] if "p_clip_issue_causal_kw" in df.columns else df["p_clip_channel_a_kw"])
    )
    pred_kw = postprocess_power(
        y_norm_total,
        c_eff,
        p_clip,
        df["rated_kw"],
        df["solar_elevation"],
        daytime_elevation_deg=float(bundle["postprocess"]["daytime_elevation_deg"]),
        upper_ratio=float(bundle["postprocess"]["upper_ratio"]),
    )
    return y_norm_total, pred_kw


def evaluate_24h_cross_midnight_capacity(
    eval_df: pd.DataFrame,
    daily_cap_df: pd.DataFrame,
    y_norm_col: str = "y_norm_pred",
    pred_same_day_col: str = "pred_kw",
    denominator_mode: str = "rated_kw",
    daytime_elevation_deg: float = 0.0,
    upper_ratio: float = 1.15,
    n_expected_site_stations: int = 7,
) -> dict[str, Any]:
    """量化 24h 滚动预测跨午夜起报（``issue_date = target_date - 1``，即仅用 ``<= d-2`` 容量）的因果敏感度。

    场景说明：当第 ``d-1`` 日白天/傍晚触发 24h 滚动预测次日 ``d`` 时，``d-1`` 日遥测尚未结算完成，
    严格因果只能使用 ``issue_date = d-1`` 对应的历史容量（依赖 ``<= d-2``）。本函数将其与同日起报
    （``<= d-1``）做并排对照，公开暴露硬件拓扑变点日（如楼顶-3 增容）上的跨午夜容量延迟影响。
    """
    from .capacity import attach_issue_date_causal_capacity

    work = eval_df.copy()
    work["_cross_midnight_issue_time"] = pd.to_datetime(work["date"]) - pd.Timedelta(days=1)
    work = attach_issue_date_causal_capacity(work, daily_cap_df, issue_time_col="_cross_midnight_issue_time")
    c_eff_lag1 = work["c_eff_issue_causal_kw"].fillna(work["c_eff_channel_a_kw"])
    p_clip_lag1 = work["p_clip_issue_causal_kw"].fillna(work["p_clip_channel_a_kw"])

    work["pred_kw_cross_midnight"] = postprocess_power(
        work[y_norm_col],
        c_eff_lag1,
        p_clip_lag1,
        work["rated_kw"],
        work["solar_elevation"],
        daytime_elevation_deg=daytime_elevation_deg,
        upper_ratio=upper_ratio,
    ).astype("float32")

    ps_same, summ_same = evaluate_predictions(
        work,
        pred_col=pred_same_day_col,
        denominator_mode=denominator_mode,
        daytime_elevation_deg=daytime_elevation_deg,
        n_expected_site_stations=n_expected_site_stations,
    )
    ps_cross, summ_cross = evaluate_predictions(
        work,
        pred_col="pred_kw_cross_midnight",
        denominator_mode=denominator_mode,
        daytime_elevation_deg=daytime_elevation_deg,
        n_expected_site_stations=n_expected_site_stations,
    )
    return {
        "same_day_summary": summ_same,
        "cross_midnight_summary": summ_cross,
        "delta_equal_acc_day_pp": float(summ_cross["equal_acc_day_pct"] - summ_same["equal_acc_day_pct"]),
        "delta_site_acc_day_pp": float(summ_cross["site_acc_day_pct"] - summ_same["site_acc_day_pct"]),
        "per_station_same_day": ps_same,
        "per_station_cross_midnight": ps_cross,
    }


def save_model_24h_registry(
    bundle: dict[str, Any],
    registry_dir: Path,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """将 24h 生产模型权重、特征元数据与校准配置持久化到 ``models/registry/model_24h/``。"""
    out_dir = Path(registry_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_components = []
    for comp in bundle["components"]:
        cname = comp["name"]
        backend = comp["backend"]
        model_files: dict[str, str] = {}
        for gname, mdl in comp["models"].items():
            safe_g = str(gname).replace("/", "_")
            if backend == "catboost":
                fname = f"{cname}__{safe_g}.cbm"
                mdl.save_model(str(out_dir / fname))
            elif backend == "xgb":
                fname = f"{cname}__{safe_g}.json"
                mdl.save_model(str(out_dir / fname))
            else:
                fname = f"{cname}__{safe_g}.joblib"
                joblib.dump(mdl, out_dir / fname)
            model_files[gname] = fname

        meta_components.append(
            {
                "name": cname,
                "backend": backend,
                "weight": float(comp["weight"]),
                "params": comp["params"],
                "final_iters": comp["final_iters"],
                "model_files": model_files,
            }
        )

    metadata = {
        "model_stage": "stage06_24h_short_term_base",
        "arch": bundle["arch"],
        "group_map": bundle.get("group_map", {}),
        "weather_strategy": bundle["weather_strategy"],
        "train_end": bundle["train_end"],
        "n_train_rows": bundle["n_train_rows"],
        "feature_cols": bundle["feature_cols"],
        "categorical_cols": bundle["categorical_cols"],
        "cat_categories": bundle["cat_categories"],
        "postprocess": bundle["postprocess"],
        "required_online_ec_hres_fields": bundle["required_online_ec_hres_fields"],
        "components": meta_components,
    }
    if extra_metadata:
        metadata["cv_benchmark"] = extra_metadata

    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out_dir


def load_model_24h_registry(registry_dir: Path) -> dict[str, Any]:
    """从 ``models/registry/model_24h/`` 加载已注册的 24h 模型包。"""
    in_dir = Path(registry_dir)
    meta = json.loads((in_dir / "metadata.json").read_text(encoding="utf-8"))

    loaded_components = []
    for comp in meta["components"]:
        backend = comp["backend"]
        models: dict[str, Any] = {}
        for gname, fname in comp["model_files"].items():
            fpath = in_dir / fname
            if backend == "catboost":
                from catboost import CatBoostRegressor

                mdl = CatBoostRegressor()
                mdl.load_model(str(fpath))
            elif backend == "xgb":
                import xgboost as xgb

                mdl = xgb.XGBRegressor()
                mdl.load_model(str(fpath))
            else:
                mdl = joblib.load(fpath)
            models[gname] = mdl
        loaded_components.append(
            {
                "name": comp["name"],
                "backend": backend,
                "weight": float(comp["weight"]),
                "params": comp["params"],
                "final_iters": comp["final_iters"],
                "models": models,
            }
        )

    return {
        "arch": meta["arch"],
        "group_map": meta.get("group_map", {}),
        "weather_strategy": meta["weather_strategy"],
        "train_end": meta["train_end"],
        "n_train_rows": meta["n_train_rows"],
        "feature_cols": meta["feature_cols"],
        "categorical_cols": meta["categorical_cols"],
        "cat_categories": meta["cat_categories"],
        "postprocess": meta["postprocess"],
        "required_online_ec_hres_fields": meta["required_online_ec_hres_fields"],
        "components": loaded_components,
        "cv_benchmark": meta.get("cv_benchmark", {}),
    }


def run_monthly_blocked_cv_m3(
    df_full: pd.DataFrame,
    feature_cols: list[str],
    blocked_folds: list[dict[str, Any]],
    lgb_params: dict[str, Any] | None = None,
    denominator_mode: str = "rated_kw",
    daytime_elevation_deg: float = 0.0,
    upper_ratio: float = 1.15,
) -> dict[str, Any]:
    """在 M3 全局模型上运行“按月留一阻塞交叉验证（±3 天隔离带）”，用于特征筛选稳态双保险。

    由于主 6 折扩展窗口早期历史样本偏短，部分跨季节特征（如 ``day_of_year``）在 13 个月全周期
    留一验证下能得到更稳定的边际贡献估计。
    """
    oof_list = []
    fold_rows = []
    p = {**DEFAULT_LGB_PARAMS, **(lgb_params or {})}

    for bf in blocked_folds:
        tr = df_full[
            ((df_full["date"] < bf["embargo_start"]) | (df_full["date"] > bf["embargo_end"]))
            & df_full["is_valid_train"]
            & (~df_full["is_night"])
        ]
        va = df_full[
            (df_full["date"] >= bf["val_start"])
            & (df_full["date"] <= bf["val_end"])
            & df_full["is_valid_eval_net"]
        ].copy()
        if len(va) == 0 or len(tr) < 500:
            continue

        # 固定树数（250 棵 @ lr=0.05），保证各特征候选集在相同容量下快速、公平对比
        x_tr_b, x_va_b, _ = _align_categoricals(tr, va, feature_cols)
        p_blk = {**p, "learning_rate": 0.05}
        mdl = lgb.LGBMRegressor(n_estimators=250, **p_blk)
        mdl.fit(x_tr_b, tr["power_norm"].to_numpy(dtype="float64"))

        day_m = ~va["is_night"].to_numpy(dtype=bool)
        yn = np.zeros(len(va), dtype="float64")
        if day_m.any():
            yn[day_m] = mdl.predict(x_va_b.loc[day_m])
        va["pred_kw"] = postprocess_power(
            yn,
            va["c_eff_channel_a_kw"],
            va["p_clip_channel_a_kw"],
            va["rated_kw"],
            va["solar_elevation"],
            daytime_elevation_deg=daytime_elevation_deg,
            upper_ratio=upper_ratio,
        ).astype("float32")
        _, summ = evaluate_predictions(va, "pred_kw", denominator_mode=denominator_mode, daytime_elevation_deg=daytime_elevation_deg)
        fold_rows.append({"fold": bf["name"], **summ})
        oof_list.append(va)

    fold_df = pd.DataFrame(fold_rows)
    oof_df = pd.concat(oof_list, ignore_index=True)
    return {
        "oof_df": oof_df,
        "fold_df": fold_df,
        "acc_day_mean": float(fold_df["equal_acc_day_pct"].mean()),
        "acc_full_mean": float(fold_df["equal_acc_full_pct"].mean()),
    }


def compute_oof_permutation_importance(
    oof_df: pd.DataFrame,
    models: dict[tuple[str, str], lgb.LGBMRegressor],
    feature_cols: list[str],
    denominator_mode: str = "rated_kw",
    daytime_elevation_deg: float = 0.0,
    upper_ratio: float = 1.15,
    n_repeats: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    """计算 M3 全局模型的向量化 OOF 置换重要性（Permutation Importance）。

    原理：在每个外层验证折上随机打乱单个特征列（重复 ``n_repeats`` 次），重新走完模型推理与四步物理后处理，
    统计“7 台等权白天准确率下降幅度（单位：百分点 pp）”。
    - 数值 > 0（且多数折为正）：说明打乱该特征会损害验证集精度，为正向有效特征；
    - 数值 <= 0：说明该特征在样本外无贡献甚至带来过拟合噪声，是特征剪枝的重点候选。
    """
    from .evaluation import resolve_denominator

    rng = np.random.default_rng(seed)
    # 预先缓存每个验证折的原始数组与基准准确率（避免在循环中重复分组/拷贝）
    fold_cache = {}
    for fold_name, grp in oof_df.groupby("fold", sort=False):
        day_g = grp[~grp["is_night"]].reset_index(drop=True)
        X_base = day_g[feature_cols].copy()
        mdl = models[(fold_name, "ALL")]
        booster = getattr(mdl, "booster_", None)
        booster_cats = getattr(booster, "pandas_categorical", None) if booster is not None else None
        cat_cols_in_order = [
            c
            for c in feature_cols
            if (
                X_base[c].dtype == "object"
                or str(X_base[c].dtype) in ("string", "str")
                or isinstance(X_base[c].dtype, pd.CategoricalDtype)
            )
        ]
        cat_info = {}
        for idx_c, c in enumerate(cat_cols_in_order):
            if booster_cats is not None and len(booster_cats) == len(cat_cols_in_order):
                cats = [str(v) for v in booster_cats[idx_c]]
            else:
                cats = sorted(oof_df[c].dropna().astype(str).unique())
            dt = pd.CategoricalDtype(categories=cats)
            X_base[c] = X_base[c].astype(str).astype(dt)
            cat_info[c] = dt
        st_slices = []
        for _, sg in day_g.groupby("station_id", sort=True):
            st_slices.append((sg.index.to_numpy(), resolve_denominator(sg, denominator_mode)))

        y_true = day_g["active_power_kw"].to_numpy(dtype="float64")
        c_eff = day_g["c_eff_channel_a_kw"].to_numpy(dtype="float64")
        p_clip = day_g["p_clip_channel_a_kw"].to_numpy(dtype="float64")
        rated = day_g["rated_kw"].to_numpy(dtype="float64")
        elev = day_g["solar_elevation"].to_numpy(dtype="float64")

        err0 = day_g["pred_kw"].to_numpy(dtype="float64") - y_true
        base_acc = float(np.mean([(1.0 - np.sqrt(np.mean(err0[idx] ** 2)) / dn) * 100.0 for idx, dn in st_slices]))
        fold_cache[fold_name] = (X_base, cat_info, y_true, st_slices, c_eff, p_clip, rated, elev, base_acc)

    rows = []
    for col in feature_cols:
        fold_drops = []
        for fold_name, (X_base, cat_info, y_true, st_slices, c_eff, p_clip, rated, elev, base_acc) in fold_cache.items():
            mdl = models[(fold_name, "ALL")]
            X_perm = X_base.copy()
            orig_vals = X_base[col].to_numpy().copy()
            dt = cat_info.get(col)
            rep_drops = []
            for _ in range(n_repeats):
                pv = rng.permutation(orig_vals)
                X_perm[col] = pd.Categorical(pv, dtype=dt) if dt is not None else pv
                yn = mdl.predict(X_perm)
                p_kw = postprocess_power(yn, c_eff, p_clip, rated, elev, daytime_elevation_deg, upper_ratio)
                err = p_kw - y_true
                perm_acc = float(np.mean([(1.0 - np.sqrt(np.mean(err[idx] ** 2)) / dn) * 100.0 for idx, dn in st_slices]))
                rep_drops.append(base_acc - perm_acc)
            fold_drops.append(float(np.mean(rep_drops)))
        rows.append(
            {
                "feature": col,
                "perm_drop_day_pp": float(np.mean(fold_drops)),
                "perm_drop_std_pp": float(np.std(fold_drops)),
                "n_pos_folds": int(sum(d > 0.0 for d in fold_drops)),
                "n_neg_folds": int(sum(d < 0.0 for d in fold_drops)),
            }
        )
    return pd.DataFrame(rows).sort_values("perm_drop_day_pp", ascending=False).reset_index(drop=True)
