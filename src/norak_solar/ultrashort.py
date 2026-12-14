"""第 7 阶段：4 小时（16 步）超短期残差精修模型、连续 24h OOF 构造与生产模型注册表。

核心工程与因果纪律：
1. **严格 1 步观测延迟契约**：左对齐区间 ``[t, t+15m)`` 下，起报时刻 ``issue_time = t0`` 能拿到的最新完整实测为
   ``obs_time = t0 - 15min``；目标时刻 ``timestamp = t0 + (h - 1)*15m = obs_time + h*15m``，严禁偷看 ``>= t0`` 实测。
2. **严禁使用 24h 训练集内拟合构造残差**：所有历史残差均基于锁定 24h 架构（``M3 + T3 + LGB_rich``）的
   **连续逐月严格折外预测（OOF）** 构造，且 6 个主 CV 验证折的训练截止日与 ``config.yaml`` 完全一致。
3. **自身优先 + 楼顶救场四态兜底**：自身观测有效时优先保留自身实时残差；自身削顶/缺测时自动借用楼顶 3 机
   高信噪比天空参考；两者皆无信号时强制令 :math:`\\Delta \\hat{y} \\equiv 0`，100% 无缝退回 24h 基座 ``U1``。
4. **晴空辐照比例缩放双参数指数衰减（``U2``）与非线性树精修（``U3``）同台实证**：
   ``U2`` 对无量纲晴空透射率误差做指数衰减后乘回目标晴空辐照，仅 2 个全局参数 ``(alpha, tau)``；
   ``U3`` 同步提供直出残差版 ``U3_direct`` 与叠加在 ``U2`` 物理基底上的非线性精修版 ``U3_hybrid``，严守“简单先行、实证晋级”。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from .capacity import attach_issue_date_causal_capacity, compute_fold_train_segment_capacity
from .evaluation import (
    FoldSpec,
    evaluate_rolling_4h_buckets,
    postprocess_power,
)
from .features import CATEGORICAL_COLS
from .modeling import (
    _align_categoricals,
    _apply_categories,
    _prepare_fold_train_target,
    build_mixed_weather_train_df,
    fit_predict_lgb_with_retrain,
)

# 4h 超短期残差模型完整 28 维严格因果特征清单（<= t_obs 实测 + t0 已知预报/天文 + 静态标识）
ULTRASHORT_FEATURE_COLS: list[str] = [
    # 1. 步长与目标锚点 (7 维)
    "horizon_h",
    "y_base_target",
    "target_cs_ghi",
    "cs_ghi_ratio",
    "target_elevation",
    "target_ssrd_kt",
    "target_tcc",
    # 2. 自身实时残差状态（严格 <= t_obs）(8 维)
    "self_resid_lag0",
    "self_resid_lag1",
    "self_resid_lag2",
    "self_resid_lag4",
    "self_resid_mean_4",
    "self_resid_trend_30m",
    "self_kt_obs_lag0",
    "self_is_obs_valid",
    # 3. 全厂高信噪比楼顶天空参考（严格 <= t_obs）(6 维)
    "site_roof_resid_med_lag0",
    "site_roof_resid_med_lag1",
    "site_roof_resid_med_lag2",
    "site_roof_resid_trend_30m",
    "site_roof_resid_std_lag0",
    "site_roof_available_cnt",
    # 4. 预报与天文演变量（目标时刻减 t_obs）(4 维)
    "delta_ssrd_kt",
    "delta_kt_ec",
    "delta_tcc",
    "delta_elevation",
    # 5. 静态设备标识 (3 维)
    "station_id",
    "area_group",
    "inverter_model",
]

# 默认 4h LightGBM 残差模型稳健超参（残差信噪比较 24h 目标低，加强正则化抑制远端噪声过拟合）
DEFAULT_U3_LGB_PARAMS: dict[str, Any] = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 200,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 2.0,
    "reg_lambda": 20.0,
    "random_state": 42,
    "n_jobs": 4,
    "verbose": -1,
}

# 锁定第 6 阶段最优 24h 基座超参（M3 + T3 + LGB_rich）
LOCKED_24H_LGB_PARAMS: dict[str, Any] = {
    "num_leaves": 47,
    "min_child_samples": 80,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.5,
    "reg_lambda": 5.0,
}

DEFAULT_ROOFTOP_REF_STATIONS: tuple[str, ...] = (
    "楼顶-1号光伏",
    "楼顶-2号光伏",
    "楼顶-3号光伏",
)


def get_continuous_24h_oof_folds() -> list[FoldSpec]:
    """返回覆盖 ``2025-07-01 ~ 2026-10-25`` 的 16 段连续逐月严格扩展窗口列表。

    - 以 ``2025-04-23 ~ 2025-06-30`` 为初始预热训练集，自 ``2025-07`` 起逐月向前严格滚动；
    - 6 个主评测折（``Fold_1_Winter_Dec`` ~ ``Fold_6_Autumn_Oct``）的边界与 ``config/config.yaml`` 完全一致；
    - 绝不触碰 ``2026-10-26 ~ 2026-11-30`` 的 36 天独立封存 Holdout。
    """
    specs = [
        ("OOF_2025_07", "2025-06-30", "2025-07-01", "2025-07-31"),
        ("OOF_2025_08", "2025-07-31", "2025-08-01", "2025-08-31"),
        ("OOF_2025_09", "2025-08-31", "2025-09-01", "2025-09-30"),
        ("OOF_2025_10", "2025-09-30", "2025-10-01", "2025-10-31"),
        ("OOF_2025_11", "2025-10-31", "2025-11-01", "2025-11-30"),
        ("Fold_1_Winter_Dec", "2025-11-30", "2025-12-01", "2025-12-31"),
        ("OOF_2026_01", "2025-12-31", "2026-01-01", "2026-01-31"),
        ("Fold_2_WinterSpring_Feb", "2026-01-31", "2026-02-01", "2026-02-28"),
        ("OOF_2026_03", "2026-02-28", "2026-03-01", "2026-03-31"),
        ("Fold_3_Spring_Apr", "2026-03-31", "2026-04-01", "2026-04-30"),
        ("OOF_2026_05", "2026-04-30", "2026-05-01", "2026-05-31"),
        ("Fold_4_Meiyu_Jun", "2026-05-31", "2026-06-01", "2026-06-30"),
        ("OOF_2026_07", "2026-06-30", "2026-07-01", "2026-07-31"),
        ("Fold_5_Summer_Aug", "2026-07-31", "2026-08-01", "2026-08-31"),
        ("OOF_2026_09_early", "2026-08-31", "2026-09-01", "2026-09-24"),
        ("Fold_6_Autumn_Oct", "2026-09-24", "2026-09-25", "2026-10-25"),
    ]
    return [
        FoldSpec(
            name=name,
            train_end=pd.Timestamp(tr_end),
            val_start=pd.Timestamp(v_start),
            val_end=pd.Timestamp(v_end),
        )
        for name, tr_end, v_start, v_end in specs
    ]


def generate_continuous_24h_oof(
    df_day0: pd.DataFrame,
    df_day1: pd.DataFrame,
    feature_cols: list[str],
    daily_cap_df: pd.DataFrame | None = None,
    folds: list[FoldSpec] | None = None,
    lgb_params: dict[str, Any] | None = None,
    daytime_elevation_deg: float = 0.0,
    upper_ratio: float = 1.15,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """用锁定的 ``M3 + T3 (Day-0/Day-1 1:1 混合) + LGB_rich`` 生成连续逐月严格 24h OOF 预测表。

    对每段验证窗内全部时间戳输出折外 ``y_norm_24h_base``（夜间强制归零），杜绝事后掩码留空引入的隐式前瞻。
    """
    use_folds = folds if folds is not None else get_continuous_24h_oof_folds()
    params = {**LOCKED_24H_LGB_PARAMS, **(lgb_params or {})}
    mixed_train = build_mixed_weather_train_df(df_day0, df_day1, weight_day0=1.0, weight_day1=1.0)

    out_d1_list: list[pd.DataFrame] = []
    out_d0_list: list[pd.DataFrame] = []

    for f in use_folds:
        tr_raw = mixed_train[
            (mixed_train["date"] <= f.train_end)
            & mixed_train["is_valid_train"]
            & (~mixed_train["is_night"])
        ]
        tr = _prepare_fold_train_target(tr_raw, daily_cap_df, f.train_end)

        va_d1 = df_day1[(df_day1["date"] >= f.val_start) & (df_day1["date"] <= f.val_end)].copy()
        va_d0 = df_day0[(df_day0["date"] >= f.val_start) & (df_day0["date"] <= f.val_end)].copy()

        day_m1 = (~va_d1["is_night"].to_numpy(dtype=bool)) & va_d1[feature_cols].notna().all(axis=1).to_numpy()
        day_m0 = (~va_d0["is_night"].to_numpy(dtype=bool)) & va_d0[feature_cols].notna().all(axis=1).to_numpy()

        x_tr, x_va1, cat_cats = _align_categoricals(
            tr,
            va_d1.loc[day_m1],
            feature_cols,
            extra_dfs=[va_d0.loc[day_m0]] if day_m0.any() else None,
        )
        preds1, mdl, _ = fit_predict_lgb_with_retrain(
            x_tr,
            tr["_y_train"].to_numpy(dtype="float64"),
            tr["date"],
            x_va1,
            params=params,
            sample_weight_tr=tr["_sample_weight"].to_numpy(dtype="float64"),
        )

        # 仅对夜间点置 0.0；白天若存在气象/特征缺失则保留 NaN，严禁伪造 0.0 kW 基准预测
        yn1 = np.where(va_d1["is_night"].to_numpy(dtype=bool), 0.0, np.nan)
        if day_m1.any():
            yn1[day_m1] = preds1
        p1_kw = postprocess_power(
            yn1,
            va_d1["c_eff_channel_a_kw"],
            va_d1["p_clip_channel_a_kw"],
            va_d1["rated_kw"],
            va_d1["solar_elevation"],
            daytime_elevation_deg=daytime_elevation_deg,
            upper_ratio=upper_ratio,
        )

        yn0 = np.where(va_d0["is_night"].to_numpy(dtype=bool), 0.0, np.nan)
        if day_m0.any():
            x_va0 = _apply_categories(va_d0.loc[day_m0], feature_cols, cat_cats)
            yn0[day_m0] = np.asarray(mdl.predict(x_va0), dtype="float64")
        p0_kw = postprocess_power(
            yn0,
            va_d0["c_eff_channel_a_kw"],
            va_d0["p_clip_channel_a_kw"],
            va_d0["rated_kw"],
            va_d0["solar_elevation"],
            daytime_elevation_deg=daytime_elevation_deg,
            upper_ratio=upper_ratio,
        )

        out_d1_list.append(
            pd.DataFrame(
                {
                    "station_id": va_d1["station_id"].to_numpy(),
                    "timestamp": va_d1["timestamp"].to_numpy(),
                    "oof_fold": f.name,
                    "y_norm_24h_base": yn1.astype("float32"),
                    "pred_24h_kw_daily_cap": p1_kw.astype("float32"),
                }
            )
        )
        out_d0_list.append(
            pd.DataFrame(
                {
                    "station_id": va_d0["station_id"].to_numpy(),
                    "timestamp": va_d0["timestamp"].to_numpy(),
                    "oof_fold": f.name,
                    "y_norm_24h_base": yn0.astype("float32"),
                    "pred_24h_kw_daily_cap": p0_kw.astype("float32"),
                }
            )
        )

    return pd.concat(out_d1_list, ignore_index=True), pd.concat(out_d0_list, ignore_index=True)


def prepare_panel_with_rt_signals(
    panel_df: pd.DataFrame,
    base_pred_df: pd.DataFrame,
    rooftop_stations: tuple[str, ...] | list[str] = DEFAULT_ROOFTOP_REF_STATIONS,
) -> pd.DataFrame:
    """将 24h 基座标幺预测挂载到主面板，并在每个时刻 ``tau`` 严格因果构造实时观测与楼顶天空参考特征。

    所有滞后量均校验精确 15 分钟时间差（防止断档跨天误拉旧值），绝不引用整日事后标志。
    """
    pred_cols = ["station_id", "timestamp", "y_norm_24h_base"]
    if "oof_fold" in base_pred_df.columns:
        pred_cols.append("oof_fold")

    sub = panel_df.merge(
        base_pred_df[pred_cols].drop_duplicates(["station_id", "timestamp"]),
        on=["station_id", "timestamp"],
        how="inner",
    )
    sub = sub.sort_values(["station_id", "timestamp"]).reset_index(drop=True)

    # 仅使用 <= tau 瞬时可得的因果判据（与 evaluation.build_rolling_4h_eval_frame 100% 一致）
    obs_usable = (
        sub["active_power_kw"].notna()
        & (sub["active_power_kw"] > 0.05)
        & (~sub["is_night"])
        & (sub["solar_elevation"] >= 5.0)
        & (sub["cs_ghi"] >= 50.0)
        & (sub["power_norm"].fillna(0.0) <= 1.8)
        & sub["y_norm_24h_base"].notna()
    )
    for flag_col in ("is_raw_missing", "is_fault_status", "is_curtailed_point", "is_rooftop_gateway_outage"):
        if flag_col in sub.columns:
            flag_b = sub[flag_col].astype("boolean").fillna(False).to_numpy(dtype=bool)
            obs_usable = obs_usable & (~flag_b)

    # 实时残差使用严格因果的当日 power_norm = P / c_eff_channel_a_kw(d-1)
    y_norm_rt = sub["power_norm"].to_numpy(dtype="float64")
    y_base_rt = sub["y_norm_24h_base"].to_numpy(dtype="float64")
    sub["obs_valid_rt"] = obs_usable.astype("int8")
    sub["self_resid_rt"] = np.where(obs_usable, y_norm_rt - y_base_rt, np.nan).astype("float32")
    sub["kt_obs_rt"] = np.where(
        obs_usable,
        np.clip(y_norm_rt / np.maximum(sub["cs_ghi"].to_numpy(dtype="float64") / 1000.0, 1e-6), 0.0, 1.25),
        np.nan,
    ).astype("float32")

    # 按单站计算严格 15m 等步长滞后（时刻 tau 处的自身历史残差状态）
    g = sub.groupby("station_id", sort=False)
    for k in (1, 2, 3, 4):
        ts_prev = g["timestamp"].shift(k)
        ok_k = (sub["timestamp"] - ts_prev) == pd.Timedelta(minutes=15 * k)
        sub[f"_self_r_lag{k}"] = np.where(ok_k, g["self_resid_rt"].shift(k), np.nan).astype("float32")

    r_mat = np.column_stack(
        [
            sub["self_resid_rt"].to_numpy(dtype="float64"),
            sub["_self_r_lag1"].to_numpy(dtype="float64"),
            sub["_self_r_lag2"].to_numpy(dtype="float64"),
            sub["_self_r_lag3"].to_numpy(dtype="float64"),
        ]
    )
    valid_cnt = np.sum(np.isfinite(r_mat), axis=1)
    r_sum = np.nansum(r_mat, axis=1)
    sub["_self_r_mean4"] = np.where(valid_cnt > 0, r_sum / np.maximum(valid_cnt, 1), np.nan).astype("float32")
    sub["_self_r_trend30"] = (sub["self_resid_rt"] - sub["_self_r_lag2"]).astype("float32")

    # 构造全厂高信噪比楼顶天空参考序列（严格按时间戳 tau 聚合 3 台楼顶有效机）
    roof_df = sub[sub["station_id"].isin(list(rooftop_stations))][
        ["timestamp", "self_resid_rt", "obs_valid_rt"]
    ].copy()
    all_ts = pd.DataFrame({"timestamp": np.sort(sub["timestamp"].unique())})

    roof_valid = roof_df[roof_df["obs_valid_rt"] == 1]
    if len(roof_valid) > 0:
        roof_agg = (
            roof_valid.groupby("timestamp", as_index=False)
            .agg(
                _roof_med0=("self_resid_rt", "median"),
                _roof_std0=("self_resid_rt", lambda s: float(np.std(s, ddof=0)) if len(s) >= 2 else np.nan),
                _roof_cnt0=("self_resid_rt", "size"),
            )
        )
    else:
        roof_agg = pd.DataFrame(columns=["timestamp", "_roof_med0", "_roof_std0", "_roof_cnt0"])

    roof_ts = all_ts.merge(roof_agg, on="timestamp", how="left").sort_values("timestamp").reset_index(drop=True)
    roof_ts["_roof_cnt0"] = roof_ts["_roof_cnt0"].fillna(0).astype("int8")
    roof_ts["_roof_med0"] = roof_ts["_roof_med0"].astype("float32")
    roof_ts["_roof_std0"] = roof_ts["_roof_std0"].astype("float32")

    for k in (1, 2):
        ts_prev = roof_ts["timestamp"].shift(k)
        ok_k = (roof_ts["timestamp"] - ts_prev) == pd.Timedelta(minutes=15 * k)
        roof_ts[f"_roof_med{k}"] = np.where(ok_k, roof_ts["_roof_med0"].shift(k), np.nan).astype("float32")
    roof_ts["_roof_trend30"] = (roof_ts["_roof_med0"] - roof_ts["_roof_med2"]).astype("float32")

    sub = sub.merge(
        roof_ts[
            [
                "timestamp",
                "_roof_med0",
                "_roof_med1",
                "_roof_med2",
                "_roof_trend30",
                "_roof_std0",
                "_roof_cnt0",
            ]
        ],
        on="timestamp",
        how="left",
    )
    return sub


def build_rolling_4h_feature_frame(
    rt_panel_df: pd.DataFrame,
    daily_cap_df: pd.DataFrame,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    horizon_steps: int = 16,
    for_training: bool = False,
    train_end_for_seg_cap: pd.Timestamp | None = None,
    daytime_elevation_deg: float = 0.0,
    upper_ratio: float = 1.15,
    include_all_target_rows: bool = False,
) -> pd.DataFrame:
    """展开 16 步（4h）严格因果滚动预测特征表，并同步附带 ``U0 (B0_4h)`` 与 ``U1 (24h 基座)`` 基准。

    当 ``for_training=False`` 且 ``include_all_target_rows=True`` 时，保留 ``is_valid_eval_net=False``
    的目标行（例如楼顶共享网关断联期白天行），专门用于离线验证无实时信号时的安全退化行为。
    """
    d_start = pd.Timestamp(start_date).normalize()
    d_end = pd.Timestamp(end_date).normalize()
    pad_start = d_start - pd.Timedelta(days=1)

    sub = rt_panel_df[(rt_panel_df["date"] >= pad_start) & (rt_panel_df["date"] <= d_end)].copy()
    sub = sub.sort_values(["station_id", "timestamp"]).reset_index(drop=True)

    if for_training and train_end_for_seg_cap is not None:
        seg_cap = compute_fold_train_segment_capacity(daily_cap_df, train_end_for_seg_cap)
        sub = sub.merge(seg_cap, on=["station_id", "date"], how="left")
        denom = sub["c_eff_train_segment_kw"].fillna(sub["c_eff_channel_a_kw"]).to_numpy(dtype="float64")
        sub["_y_norm_target"] = (sub["active_power_kw"].to_numpy(dtype="float64") / np.maximum(denom, 1.0)).astype(
            "float32"
        )
    else:
        sub["_y_norm_target"] = sub["power_norm"].astype("float32")

    g = sub.groupby("station_id", sort=False)
    pieces: list[pd.DataFrame] = []

    for h in range(1, horizon_steps + 1):
        ts_obs = g["timestamp"].shift(h)
        step_ok = (sub["timestamp"] - ts_obs) == pd.Timedelta(minutes=15 * h)
        in_win = (sub["date"] >= d_start) & (sub["date"] <= d_end) & step_ok

        if for_training:
            obs_v = g["obs_valid_rt"].shift(h).fillna(0).to_numpy(dtype="int8")
            roof_c = g["_roof_cnt0"].shift(h).fillna(0).to_numpy(dtype="int8")
            has_rt = (obs_v == 1) | (roof_c >= 1)
            mask = (
                in_win
                & sub["is_valid_train"]
                & (~sub["is_night"])
                & has_rt
                & sub["_y_norm_target"].between(0.0, 1.8)
                & sub["y_norm_24h_base"].notna()
            )
        else:
            if include_all_target_rows:
                mask = in_win & sub["y_norm_24h_base"].notna()
            else:
                mask = in_win & sub["is_valid_eval_net"] & sub["y_norm_24h_base"].notna()

        if not mask.any():
            continue

        idx = np.where(mask.to_numpy(dtype=bool))[0]
        target_cs = sub["cs_ghi"].iloc[idx].to_numpy(dtype="float64")
        obs_cs = g["cs_ghi"].shift(h).iloc[idx].to_numpy(dtype="float64")
        cs_ratio = np.clip(target_cs / np.maximum(obs_cs, 50.0), 0.0, 2.0).astype("float32")

        part = pd.DataFrame(
            {
                "station_id": sub["station_id"].iloc[idx].to_numpy(),
                "area_group": sub["area_group"].iloc[idx].to_numpy(),
                "inverter_model": sub["inverter_model"].iloc[idx].to_numpy(),
                "rated_kw": sub["rated_kw"].iloc[idx].to_numpy(dtype="float32"),
                "timestamp": sub["timestamp"].iloc[idx].to_numpy(),
                "date": sub["date"].iloc[idx].to_numpy(),
                "horizon_h": np.full(len(idx), h, dtype="int16"),
                "active_power_kw": sub["active_power_kw"].iloc[idx].to_numpy(dtype="float32"),
                "solar_elevation": sub["solar_elevation"].iloc[idx].to_numpy(dtype="float32"),
                "is_night": sub["is_night"].iloc[idx].to_numpy(dtype=bool),
                "is_curtailed_point": (
                    sub["is_curtailed_point"].iloc[idx].to_numpy(dtype=bool)
                    if "is_curtailed_point" in sub.columns
                    else np.zeros(len(idx), dtype=bool)
                ),
                "c_eff_channel_a_kw": sub["c_eff_channel_a_kw"].iloc[idx].to_numpy(dtype="float32"),
                "p_clip_channel_a_kw": sub["p_clip_channel_a_kw"].iloc[idx].to_numpy(dtype="float32"),
                # 目标锚点特征
                "y_base_target": sub["y_norm_24h_base"].iloc[idx].to_numpy(dtype="float32"),
                "target_cs_ghi": target_cs.astype("float32"),
                "obs_cs_ghi": obs_cs.astype("float32"),
                "cs_ghi_ratio": cs_ratio,
                "target_elevation": sub["solar_elevation"].iloc[idx].to_numpy(dtype="float32"),
                "target_ssrd_kt": sub["ssrd_kt"].iloc[idx].to_numpy(dtype="float32"),
                "target_tcc": sub["tcc"].iloc[idx].to_numpy(dtype="float32"),
                # 自身实时残差特征（严格 <= t_obs）
                "self_resid_lag0": g["self_resid_rt"].shift(h).iloc[idx].to_numpy(dtype="float32"),
                "self_resid_lag1": g["_self_r_lag1"].shift(h).iloc[idx].to_numpy(dtype="float32"),
                "self_resid_lag2": g["_self_r_lag2"].shift(h).iloc[idx].to_numpy(dtype="float32"),
                "self_resid_lag4": g["_self_r_lag4"].shift(h).iloc[idx].to_numpy(dtype="float32"),
                "self_resid_mean_4": g["_self_r_mean4"].shift(h).iloc[idx].to_numpy(dtype="float32"),
                "self_resid_trend_30m": g["_self_r_trend30"].shift(h).iloc[idx].to_numpy(dtype="float32"),
                "self_kt_obs_lag0": g["kt_obs_rt"].shift(h).iloc[idx].to_numpy(dtype="float32"),
                "self_is_obs_valid": g["obs_valid_rt"].shift(h).iloc[idx].fillna(0).to_numpy(dtype="int8"),
                # 楼顶高信噪比天空参考（严格 <= t_obs）
                "site_roof_resid_med_lag0": g["_roof_med0"].shift(h).iloc[idx].to_numpy(dtype="float32"),
                "site_roof_resid_med_lag1": g["_roof_med1"].shift(h).iloc[idx].to_numpy(dtype="float32"),
                "site_roof_resid_med_lag2": g["_roof_med2"].shift(h).iloc[idx].to_numpy(dtype="float32"),
                "site_roof_resid_trend_30m": g["_roof_trend30"].shift(h).iloc[idx].to_numpy(dtype="float32"),
                "site_roof_resid_std_lag0": g["_roof_std0"].shift(h).iloc[idx].to_numpy(dtype="float32"),
                "site_roof_available_cnt": g["_roof_cnt0"].shift(h).iloc[idx].fillna(0).to_numpy(dtype="int8"),
                # 预报与天文演变量（target 减去 t_obs）
                "delta_ssrd_kt": (
                    sub["ssrd_kt"].iloc[idx].to_numpy(dtype="float32")
                    - g["ssrd_kt"].shift(h).iloc[idx].to_numpy(dtype="float32")
                ),
                "delta_kt_ec": (
                    sub["kt_ec"].iloc[idx].to_numpy(dtype="float32")
                    - g["kt_ec"].shift(h).iloc[idx].to_numpy(dtype="float32")
                ),
                "delta_tcc": (
                    sub["tcc"].iloc[idx].to_numpy(dtype="float32")
                    - g["tcc"].shift(h).iloc[idx].to_numpy(dtype="float32")
                ),
                "delta_elevation": (
                    sub["solar_elevation"].iloc[idx].to_numpy(dtype="float32")
                    - g["solar_elevation"].shift(h).iloc[idx].to_numpy(dtype="float32")
                ),
                # 残差真值标签 r = y_norm_actual - y_base_target
                "resid_target": (
                    sub["_y_norm_target"].iloc[idx].to_numpy(dtype="float32")
                    - sub["y_norm_24h_base"].iloc[idx].to_numpy(dtype="float32")
                ),
            }
        )
        part["issue_time"] = part["timestamp"] - pd.Timedelta(minutes=15 * (h - 1))
        part["obs_time"] = part["timestamp"] - pd.Timedelta(minutes=15 * h)
        part["has_any_rt_signal"] = (part["self_is_obs_valid"] == 1) | (part["site_roof_available_cnt"] >= 1)
        pieces.append(part)

    if not pieces:
        return pd.DataFrame()

    rdf = pd.concat(pieces, ignore_index=True)

    if not for_training:
        rdf = attach_issue_date_causal_capacity(rdf, daily_cap_df, issue_time_col="issue_time")
        rdf["c_eff_eval_kw"] = rdf["c_eff_issue_causal_kw"].fillna(rdf["c_eff_channel_a_kw"]).astype("float32")
        rdf["p_clip_eval_kw"] = rdf["p_clip_issue_causal_kw"].fillna(rdf["p_clip_channel_a_kw"]).astype("float32")

        # U1：24h 基座直出（零实时修正）
        rdf["pred_u1"] = postprocess_power(
            rdf["y_base_target"],
            rdf["c_eff_eval_kw"],
            rdf["p_clip_eval_kw"],
            rdf["rated_kw"],
            rdf["solar_elevation"],
            daytime_elevation_deg=daytime_elevation_deg,
            upper_ratio=upper_ratio,
        ).astype("float32")

        # U0：第 4 阶段 B0_4h 实测晴空持续法（无有效实时观测时回退 B1_24h = ssrd_kt/1000）
        y_b1 = rdf["target_ssrd_kt"].to_numpy(dtype="float64") / 1000.0
        y_pers = rdf["self_kt_obs_lag0"].to_numpy(dtype="float64") * (
            rdf["target_cs_ghi"].to_numpy(dtype="float64") / 1000.0
        )
        obs_ok = (rdf["self_is_obs_valid"].to_numpy(dtype="int8") == 1) & np.isfinite(y_pers)
        rdf["pred_u0"] = postprocess_power(
            np.where(obs_ok, y_pers, y_b1),
            rdf["c_eff_eval_kw"],
            rdf["p_clip_eval_kw"],
            rdf["rated_kw"],
            rdf["solar_elevation"],
            daytime_elevation_deg=daytime_elevation_deg,
            upper_ratio=upper_ratio,
        ).astype("float32")

    for col in CATEGORICAL_COLS:
        if col in rdf.columns:
            rdf[col] = rdf[col].astype("category")

    return rdf


def compute_u2_reference_residual(
    df: pd.DataFrame,
    w_self: float = 1.0,
    allow_rooftop_fallback: bool = True,
) -> np.ndarray:
    """按四态兜底规则构造 ``U2`` 参考实时残差 :math:`\\bar{e}_{\\text{ref}, i}(t_{\\text{obs}})`。

    默认 ``w_self=1.0, allow_rooftop_fallback=True``（经 6 折 CV 实证最优的“自身优先 + 楼顶救场”策略）：
    - 态 1（自身有效 且 楼顶有效）：``w_self * self + (1 - w_self) * roof``（默认直接取 ``self``，保留单机局地偏置）；
    - 态 2（自身无效/削顶 但 楼顶有效）：``site_roof_resid_med_lag0``（拯救限电平顶期 ``南-1``，仅在 ``allow_rooftop_fallback=True`` 时启用）；
    - 态 3（自身有效 但 楼顶全断联）：``self_resid_lag0``（楼顶网关断联期停车场独立续跑）；
    - 态 4（两者皆无效）：``0.0``（100% 无缝退回 24h 基座 ``U1``）。
    """
    s_val = df["self_resid_lag0"].to_numpy(dtype="float64")
    r_val = df["site_roof_resid_med_lag0"].to_numpy(dtype="float64")
    s_ok = (df["self_is_obs_valid"].to_numpy(dtype="int8") == 1) & np.isfinite(s_val)
    r_ok = (df["site_roof_available_cnt"].to_numpy(dtype="int8") >= 1) & np.isfinite(r_val)

    e_ref = np.zeros(len(df), dtype="float64")
    both = s_ok & r_ok
    only_s = s_ok & (~r_ok)
    only_r = (~s_ok) & r_ok

    e_ref[both] = w_self * s_val[both] + (1.0 - w_self) * r_val[both]
    e_ref[only_s] = s_val[only_s]
    if allow_rooftop_fallback:
        e_ref[only_r] = r_val[only_r]
    return e_ref


def fit_u2_exp_decay(
    train_df: pd.DataFrame,
    w_self: float = 1.0,
    allow_rooftop_fallback: bool = True,
    use_cs_scaling: bool = True,
    tau_bounds: tuple[float, float] = (0.5, 24.0),
) -> dict[str, Any]:
    """在训练折内用“闭式 :math:`\\alpha^*(\\tau)` + 1D 全局寻优”拟合 ``U2`` 双参数指数衰减模型。

    当 ``use_cs_scaling=True``（默认，物理晴空缩放版）时：
    :math:`\\Delta \\hat{y}(t_0, h) = \\alpha \\cdot \\exp(-h/\\tau) \\cdot \\text{cs\\_ghi\\_ratio}(t_0, h) \\cdot \\bar{e}_{\\text{ref}}(t_{\\text{obs}})`，
    等价于对无量纲晴空透射率误差做指数衰减后乘回目标晴空辐照（零额外自由参数）。
    """
    e_ref = compute_u2_reference_residual(
        train_df,
        w_self=w_self,
        allow_rooftop_fallback=allow_rooftop_fallback,
    )
    if use_cs_scaling and "cs_ghi_ratio" in train_df.columns:
        e_eff = e_ref * train_df["cs_ghi_ratio"].to_numpy(dtype="float64")
    else:
        e_eff = e_ref

    h = train_df["horizon_h"].to_numpy(dtype="float64")
    y_r = train_df["resid_target"].to_numpy(dtype="float64")

    ok = (e_eff != 0.0) & np.isfinite(e_eff) & np.isfinite(y_r)
    e_ok = e_eff[ok]
    h_ok = h[ok]
    r_ok = y_r[ok]

    if len(r_ok) < 50:
        return {
            "alpha": 0.0,
            "tau_steps": 4.0,
            "half_life_min": 41.59,
            "w_self": float(w_self),
            "allow_rooftop_fallback": bool(allow_rooftop_fallback),
            "use_cs_scaling": bool(use_cs_scaling),
            "train_mse": np.nan,
        }

    def solve_alpha_and_mse(tau: float) -> tuple[float, float]:
        basis = np.exp(-h_ok / tau) * e_ok
        denom = float(np.dot(basis, basis))
        if denom <= 1e-12:
            return 0.0, float(np.mean(r_ok**2))
        alpha = float(np.clip(np.dot(basis, r_ok) / denom, 0.0, 1.5))
        diff = r_ok - alpha * basis
        return alpha, float(np.mean(diff * diff))

    grid_taus = np.linspace(tau_bounds[0], tau_bounds[1], 48)
    best_grid_tau = float(min(grid_taus, key=lambda t: solve_alpha_and_mse(float(t))[1]))
    lo = max(tau_bounds[0], best_grid_tau - 1.5)
    hi = min(tau_bounds[1], best_grid_tau + 1.5)
    opt = minimize_scalar(lambda t: solve_alpha_and_mse(float(t))[1], bounds=(lo, hi), method="bounded")
    best_tau = float(opt.x)
    best_alpha, best_mse = solve_alpha_and_mse(best_tau)

    return {
        "alpha": best_alpha,
        "tau_steps": best_tau,
        "half_life_min": float(15.0 * best_tau * np.log(2.0)),
        "w_self": float(w_self),
        "allow_rooftop_fallback": bool(allow_rooftop_fallback),
        "use_cs_scaling": bool(use_cs_scaling),
        "train_mse": best_mse,
    }


def predict_u2_exp_decay(
    df: pd.DataFrame,
    u2_params: dict[str, Any],
    daytime_elevation_deg: float = 0.0,
    upper_ratio: float = 1.15,
    tail_taper_start_h: int | None = None,
    horizon_steps: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """用拟合好的 ``U2`` 参数预测残差 ``delta_y_norm`` 与物理功率 ``pred_kw``（float32 对齐 ``pred_u1``）。"""
    alpha = float(u2_params["alpha"])
    tau = float(u2_params["tau_steps"])
    w_self = float(u2_params.get("w_self", 1.0))
    allow_fb = bool(u2_params.get("allow_rooftop_fallback", True))
    use_cs = bool(u2_params.get("use_cs_scaling", True))

    e_ref = compute_u2_reference_residual(df, w_self=w_self, allow_rooftop_fallback=allow_fb)
    if use_cs and "cs_ghi_ratio" in df.columns:
        e_eff = e_ref * df["cs_ghi_ratio"].to_numpy(dtype="float64")
    else:
        e_eff = e_ref

    h = df["horizon_h"].to_numpy(dtype="float64")
    raw_delta = alpha * np.exp(-h / max(tau, 1e-6)) * e_eff
    return apply_4h_residual_to_power(
        df,
        raw_delta,
        daytime_elevation_deg=daytime_elevation_deg,
        upper_ratio=upper_ratio,
        tail_taper_start_h=tail_taper_start_h,
        horizon_steps=horizon_steps,
    )


def apply_4h_residual_to_power(
    df: pd.DataFrame,
    raw_delta_y_norm: np.ndarray,
    daytime_elevation_deg: float = 0.0,
    upper_ratio: float = 1.15,
    tail_taper_start_h: int | None = None,
    horizon_steps: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """将 4h 残差经无信号硬门控（及可选末步平滑收尾）叠加至 24h 基座并走四步物理后处理。"""
    is_night = df["is_night"].to_numpy(dtype=bool)
    has_rt = df["has_any_rt_signal"].to_numpy(dtype=bool)
    delta = np.where((~is_night) & has_rt, np.asarray(raw_delta_y_norm, dtype="float64"), 0.0)

    if tail_taper_start_h is not None:
        h = df["horizon_h"].to_numpy(dtype="float64")
        span = float(horizon_steps + 1 - tail_taper_start_h)
        prog = np.clip((h - (tail_taper_start_h - 1)) / max(span, 1.0), 0.0, 1.0)
        taper = np.where(h >= tail_taper_start_h, 0.5 * (1.0 + np.cos(np.pi * prog)), 1.0)
        delta = delta * taper

    y_norm_4h = df["y_base_target"].to_numpy(dtype="float64") + delta
    if "c_eff_eval_kw" in df.columns:
        c_eff = df["c_eff_eval_kw"]
    elif "c_eff_issue_causal_kw" in df.columns:
        c_eff = df["c_eff_issue_causal_kw"]
    else:
        c_eff = df["c_eff_channel_a_kw"]

    if "p_clip_eval_kw" in df.columns:
        p_clip = df["p_clip_eval_kw"]
    elif "p_clip_issue_causal_kw" in df.columns:
        p_clip = df["p_clip_issue_causal_kw"]
    else:
        p_clip = df["p_clip_channel_a_kw"]
    pred_kw = postprocess_power(
        y_norm_4h,
        c_eff,
        p_clip,
        df["rated_kw"],
        df["solar_elevation"],
        daytime_elevation_deg=daytime_elevation_deg,
        upper_ratio=upper_ratio,
    ).astype("float32")
    return delta.astype("float32"), pred_kw


def run_4h_cv(
    rt_panel_df: pd.DataFrame,
    daily_cap_df: pd.DataFrame,
    folds: list[FoldSpec],
    buckets: dict[str, list[int]],
    feature_cols: list[str] = ULTRASHORT_FEATURE_COLS,
    u3_lgb_params: dict[str, Any] | None = None,
    horizon_steps: int = 16,
    denominator_mode: str = "rated_kw",
    daytime_elevation_deg: float = 0.0,
    upper_ratio: float = 1.15,
    tail_taper_start_h: int | None = None,
    extra_rt_panel_df: pd.DataFrame | None = None,
    max_estimators: int = 1200,
    early_stopping_rounds: int = 50,
    retrain_scale: float = 1.15,
) -> dict[str, Any]:
    """执行第 7 阶段 6 折严格滚动 CV，全面对比递进方案：

    - ``U0``：``B0_4h`` 实测晴空持续法；
    - ``U1``：第 6 阶段锁定 24h 基座直出；
    - ``U2_raw``：基础双参数指数衰减（无晴空缩放，自身优先 + 楼顶救场）；
    - ``U2_self``：晴空缩放双参数指数衰减（仅自身，禁用楼顶救场，用于量化楼顶参考价值）；
    - ``U2``：晴空缩放双参数指数衰减（自身优先 + 楼顶救场四态兜底，仅 2 个全局参数）；
    - ``U3_direct``：LightGBM 直接拟合完整残差；
    - ``U3_hybrid``：以 ``U2`` 为物理基底，LightGBM 叠加学习非线性残差修正。
    """
    params = {**DEFAULT_U3_LGB_PARAMS, **(u3_lgb_params or {})}
    panel_start = rt_panel_df["date"].min()
    max_train_end = max(f.train_end for f in folds)

    full_train_pool = build_rolling_4h_feature_frame(
        rt_panel_df,
        daily_cap_df,
        start_date=panel_start,
        end_date=max_train_end,
        horizon_steps=horizon_steps,
        for_training=True,
        train_end_for_seg_cap=None,
        daytime_elevation_deg=daytime_elevation_deg,
        upper_ratio=upper_ratio,
    )

    oof_parts: list[pd.DataFrame] = []
    extra_oof_parts: list[pd.DataFrame] = []
    u2_fold_params: list[dict[str, Any]] = []
    u3_direct_iters: list[int] = []
    u3_hybrid_iters: list[int] = []
    u3_fit_sec = 0.0

    hyb_cols = list(feature_cols) + ["u2_delta_prior"]

    for f in folds:
        tr = full_train_pool[full_train_pool["date"] <= f.train_end].copy()
        seg_cap = compute_fold_train_segment_capacity(daily_cap_df, f.train_end)
        tr = tr.merge(seg_cap, on=["station_id", "date"], how="left")
        denom = tr["c_eff_train_segment_kw"].fillna(tr["c_eff_channel_a_kw"]).to_numpy(dtype="float64")
        y_actual_norm = tr["active_power_kw"].to_numpy(dtype="float64") / np.maximum(denom, 1.0)
        tr["resid_target"] = (y_actual_norm - tr["y_base_target"].to_numpy(dtype="float64")).astype("float32")
        tr = tr[np.isfinite(tr["resid_target"]) & (y_actual_norm >= 0.0) & (y_actual_norm <= 1.8)].copy()

        va = build_rolling_4h_feature_frame(
            rt_panel_df,
            daily_cap_df,
            start_date=f.val_start,
            end_date=f.val_end,
            horizon_steps=horizon_steps,
            for_training=False,
            daytime_elevation_deg=daytime_elevation_deg,
            upper_ratio=upper_ratio,
        )
        va["fold"] = f.name

        # 1) 三档 U2 双参数指数衰减
        u2_raw_p = fit_u2_exp_decay(tr, w_self=1.0, allow_rooftop_fallback=True, use_cs_scaling=False)
        u2_self_p = fit_u2_exp_decay(tr, w_self=1.0, allow_rooftop_fallback=False, use_cs_scaling=True)
        u2_p = fit_u2_exp_decay(tr, w_self=1.0, allow_rooftop_fallback=True, use_cs_scaling=True)
        u2_fold_params.append(
            {
                "fold": f.name,
                "alpha": u2_p["alpha"],
                "tau_steps": u2_p["tau_steps"],
                "half_life_min": u2_p["half_life_min"],
                "raw_alpha": u2_raw_p["alpha"],
                "raw_tau_steps": u2_raw_p["tau_steps"],
                "train_mse": u2_p["train_mse"],
            }
        )

        d_raw, p_raw = predict_u2_exp_decay(
            va,
            u2_raw_p,
            daytime_elevation_deg=daytime_elevation_deg,
            upper_ratio=upper_ratio,
            tail_taper_start_h=tail_taper_start_h,
            horizon_steps=horizon_steps,
        )
        d_self, p_self = predict_u2_exp_decay(
            va,
            u2_self_p,
            daytime_elevation_deg=daytime_elevation_deg,
            upper_ratio=upper_ratio,
            tail_taper_start_h=tail_taper_start_h,
            horizon_steps=horizon_steps,
        )
        d_u2, p_u2 = predict_u2_exp_decay(
            va,
            u2_p,
            daytime_elevation_deg=daytime_elevation_deg,
            upper_ratio=upper_ratio,
            tail_taper_start_h=tail_taper_start_h,
            horizon_steps=horizon_steps,
        )
        # U3_hybrid 的先验特征 u2_delta_prior 必须使用未收尾的原始 U2 残差，收尾仅在最终后处理施加一次
        d_u2_untapered, _ = predict_u2_exp_decay(
            va,
            u2_p,
            daytime_elevation_deg=daytime_elevation_deg,
            upper_ratio=upper_ratio,
            tail_taper_start_h=None,
            horizon_steps=horizon_steps,
        )
        va["delta_u2_raw"] = d_raw
        va["pred_u2_raw"] = p_raw
        va["delta_u2_self"] = d_self
        va["pred_u2_self"] = p_self
        va["delta_u2"] = d_u2
        va["pred_u2"] = p_u2

        # 为 U3_hybrid 构造折内无泄漏的 u2_delta_prior
        e_tr = compute_u2_reference_residual(tr, w_self=1.0, allow_rooftop_fallback=True) * tr["cs_ghi_ratio"].to_numpy(dtype="float64")
        tr["u2_delta_prior"] = (
            u2_p["alpha"] * np.exp(-tr["horizon_h"].to_numpy(dtype="float64") / u2_p["tau_steps"]) * e_tr
        ).astype("float32")
        tr["u3_hyb_target"] = (tr["resid_target"] - tr["u2_delta_prior"]).astype("float32")
        va["u2_delta_prior"] = d_u2_untapered

        # 2) 准备辅助验证集（Day-0）
        va_active_m = (~va["is_night"].to_numpy(dtype=bool)) & va["has_any_rt_signal"].to_numpy(dtype=bool)
        extra_va = None
        extra_active_m = None
        extra_slices = None
        if extra_rt_panel_df is not None:
            extra_va = build_rolling_4h_feature_frame(
                extra_rt_panel_df,
                daily_cap_df,
                start_date=f.val_start,
                end_date=f.val_end,
                horizon_steps=horizon_steps,
                for_training=False,
                daytime_elevation_deg=daytime_elevation_deg,
                upper_ratio=upper_ratio,
            )
            extra_va["fold"] = f.name
            ed_u2, ep_u2 = predict_u2_exp_decay(
                extra_va,
                u2_p,
                daytime_elevation_deg=daytime_elevation_deg,
                upper_ratio=upper_ratio,
                tail_taper_start_h=tail_taper_start_h,
                horizon_steps=horizon_steps,
            )
            ed_u2_untapered, _ = predict_u2_exp_decay(
                extra_va,
                u2_p,
                daytime_elevation_deg=daytime_elevation_deg,
                upper_ratio=upper_ratio,
                tail_taper_start_h=None,
                horizon_steps=horizon_steps,
            )
            extra_va["delta_u2"] = ed_u2
            extra_va["pred_u2"] = ep_u2
            extra_va["u2_delta_prior"] = ed_u2_untapered
            extra_active_m = (~extra_va["is_night"].to_numpy(dtype=bool)) & extra_va["has_any_rt_signal"].to_numpy(dtype=bool)
            if extra_active_m.any():
                extra_slices = [extra_va.loc[extra_active_m]]

        # 3) U3_direct（LightGBM 直接拟合残差）
        x_tr_d, x_va_d, cat_d = _align_categoricals(tr, va.loc[va_active_m], feature_cols, extra_dfs=extra_slices)
        t0 = time.perf_counter()
        raw_dir_act, mdl_dir, it_dir = fit_predict_lgb_with_retrain(
            x_tr_d,
            tr["resid_target"].to_numpy(dtype="float64"),
            tr["date"],
            x_va_d,
            params=params,
            max_estimators=max_estimators,
            early_stopping_rounds=early_stopping_rounds,
            retrain_scale=retrain_scale,
        )
        u3_direct_iters.append(int(it_dir))

        raw_dir_full = np.zeros(len(va), dtype="float64")
        raw_dir_full[va_active_m] = raw_dir_act
        d_dir, p_dir = apply_4h_residual_to_power(
            va,
            raw_dir_full,
            daytime_elevation_deg=daytime_elevation_deg,
            upper_ratio=upper_ratio,
            tail_taper_start_h=tail_taper_start_h,
            horizon_steps=horizon_steps,
        )
        va["delta_u3_direct"] = d_dir
        va["pred_u3_direct"] = p_dir

        # 4) U3_hybrid（在 U2 物理基底之上学习非线性残差修正）
        x_tr_h, x_va_h, cat_h = _align_categoricals(tr, va.loc[va_active_m], hyb_cols, extra_dfs=extra_slices)
        raw_hyb_act, mdl_hyb, it_hyb = fit_predict_lgb_with_retrain(
            x_tr_h,
            tr["u3_hyb_target"].to_numpy(dtype="float64"),
            tr["date"],
            x_va_h,
            params=params,
            max_estimators=max_estimators,
            early_stopping_rounds=early_stopping_rounds,
            retrain_scale=retrain_scale,
        )
        u3_fit_sec += time.perf_counter() - t0
        u3_hybrid_iters.append(int(it_hyb))

        raw_hyb_full = va["u2_delta_prior"].to_numpy(dtype="float64").copy()
        raw_hyb_full[va_active_m] = raw_hyb_full[va_active_m] + raw_hyb_act
        d_hyb, p_hyb = apply_4h_residual_to_power(
            va,
            raw_hyb_full,
            daytime_elevation_deg=daytime_elevation_deg,
            upper_ratio=upper_ratio,
            tail_taper_start_h=tail_taper_start_h,
            horizon_steps=horizon_steps,
        )
        va["delta_u3_hybrid"] = d_hyb
        va["pred_u3_hybrid"] = p_hyb
        oof_parts.append(va)

        if extra_va is not None and extra_active_m is not None:
            edir_full = np.zeros(len(extra_va), dtype="float64")
            ehyb_full = extra_va["u2_delta_prior"].to_numpy(dtype="float64").copy()
            if extra_active_m.any():
                x_ed = _apply_categories(extra_va.loc[extra_active_m], feature_cols, cat_d)
                edir_full[extra_active_m] = np.asarray(mdl_dir.predict(x_ed), dtype="float64")
                x_eh = _apply_categories(extra_va.loc[extra_active_m], hyb_cols, cat_h)
                ehyb_full[extra_active_m] = ehyb_full[extra_active_m] + np.asarray(mdl_hyb.predict(x_eh), dtype="float64")
            ed_dir, ep_dir = apply_4h_residual_to_power(
                extra_va,
                edir_full,
                daytime_elevation_deg=daytime_elevation_deg,
                upper_ratio=upper_ratio,
                tail_taper_start_h=tail_taper_start_h,
                horizon_steps=horizon_steps,
            )
            ed_hyb, ep_hyb = apply_4h_residual_to_power(
                extra_va,
                ehyb_full,
                daytime_elevation_deg=daytime_elevation_deg,
                upper_ratio=upper_ratio,
                tail_taper_start_h=tail_taper_start_h,
                horizon_steps=horizon_steps,
            )
            extra_va["delta_u3_direct"] = ed_dir
            extra_va["pred_u3_direct"] = ep_dir
            extra_va["delta_u3_hybrid"] = ed_hyb
            extra_va["pred_u3_hybrid"] = ep_hyb
            extra_oof_parts.append(extra_va)

    oof_df = pd.concat(oof_parts, ignore_index=True)

    def _agg_buckets(df_in: pd.DataFrame, model_specs: list[tuple[str, str]]) -> dict[str, pd.DataFrame]:
        out_tbls: dict[str, pd.DataFrame] = {}
        for mkey, pcol in model_specs:
            rows = []
            for fname, fgrp in df_in.groupby("fold", sort=False):
                bk = evaluate_rolling_4h_buckets(
                    fgrp,
                    pred_col=pcol,
                    buckets=buckets,
                    denominator_mode=denominator_mode,
                    daytime_elevation_deg=daytime_elevation_deg,
                )
                bk["fold"] = fname
                rows.append(bk)
            out_tbls[mkey] = (
                pd.concat(rows, ignore_index=True)
                .groupby(["bucket", "h_min", "h_max"], sort=False, as_index=False)
                .agg(
                    acc_day_6f=("equal_acc_day_pct", "mean"),
                    acc_full_6f=("equal_acc_full_pct", "mean"),
                    acc_day_eff_6f=("equal_acc_day_eff_pct", "mean"),
                    site_acc_day_6f=("site_acc_day_pct", "mean"),
                    site_acc_full_6f=("site_acc_full_pct", "mean"),
                    mae_day_kw=("mean_mae_day_kw", "mean"),
                    min_night_zero_pct=("min_night_zero_pct", "min"),
                )
            )
        return out_tbls

    main_specs = [
        ("U0", "pred_u0"),
        ("U1", "pred_u1"),
        ("U2_raw", "pred_u2_raw"),
        ("U2_self", "pred_u2_self"),
        ("U2", "pred_u2"),
        ("U3_direct", "pred_u3_direct"),
        ("U3_hybrid", "pred_u3_hybrid"),
    ]
    res: dict[str, Any] = {
        "oof_df": oof_df,
        "bucket_tables": _agg_buckets(oof_df, main_specs),
        "u2_fold_params": pd.DataFrame(u2_fold_params),
        "u3_direct_mean_iters": float(np.mean(u3_direct_iters)) if u3_direct_iters else 0.0,
        "u3_hybrid_mean_iters": float(np.mean(u3_hybrid_iters)) if u3_hybrid_iters else 0.0,
        "u3_fit_time_sec": float(u3_fit_sec),
    }

    if extra_oof_parts:
        extra_oof_df = pd.concat(extra_oof_parts, ignore_index=True)
        res["extra_oof_df"] = extra_oof_df
        res["extra_bucket_tables"] = _agg_buckets(
            extra_oof_df,
            [("U0", "pred_u0"), ("U1", "pred_u1"), ("U2", "pred_u2"), ("U3_direct", "pred_u3_direct"), ("U3_hybrid", "pred_u3_hybrid")],
        )

    return res


def train_production_4h_model(
    rt_panel_df: pd.DataFrame,
    daily_cap_df: pd.DataFrame,
    train_end: str | pd.Timestamp,
    selected_mode: str = "u2",
    feature_cols: list[str] = ULTRASHORT_FEATURE_COLS,
    u3_lgb_params: dict[str, Any] | None = None,
    w_self: float = 1.0,
    allow_rooftop_fallback: bool = True,
    use_cs_scaling: bool = True,
    horizon_steps: int = 16,
    daytime_elevation_deg: float = 0.0,
    upper_ratio: float = 1.15,
    tail_taper_start_h: int | None = None,
    train_u3_companion: bool = True,
    max_estimators: int = 1200,
    early_stopping_rounds: int = 50,
    retrain_scale: float = 1.15,
) -> dict[str, Any]:
    """按严格截止日 ``train_end``（如 2026-10-25，绝不触碰 Holdout）训练可注册的 4h 生产模型包。

    - ``selected_mode`` 决定线上默认推理模式（``"u2"`` | ``"u3_hybrid"`` | ``"u3_direct"``）；
    - 始终拟合 ``U2`` 晴空缩放双参数指数衰减模型（仅 2 参数，毫秒级推理）；
    - 当 ``selected_mode != "u2"`` 或 ``train_u3_companion=True`` 时同步训练伴随 ``U3_hybrid`` 对照模型。
    """
    if selected_mode not in ("u2", "u3_hybrid", "u3_direct"):
        raise ValueError(f"不支持的 selected_mode: {selected_mode!r}")

    t_end = pd.Timestamp(train_end).normalize()
    params = {**DEFAULT_U3_LGB_PARAMS, **(u3_lgb_params or {})}

    tr = build_rolling_4h_feature_frame(
        rt_panel_df,
        daily_cap_df,
        start_date=rt_panel_df["date"].min(),
        end_date=t_end,
        horizon_steps=horizon_steps,
        for_training=True,
        train_end_for_seg_cap=t_end,
        daytime_elevation_deg=daytime_elevation_deg,
        upper_ratio=upper_ratio,
    )

    u2_params = fit_u2_exp_decay(
        tr,
        w_self=w_self,
        allow_rooftop_fallback=allow_rooftop_fallback,
        use_cs_scaling=use_cs_scaling,
    )

    u3_model = None
    u3_final_iters = 0
    use_u3_cols = list(feature_cols) + (["u2_delta_prior"] if selected_mode != "u3_direct" else [])
    cat_categories: dict[str, list[str]] = {}

    if selected_mode != "u2" or train_u3_companion:
        e_tr = compute_u2_reference_residual(tr, w_self=w_self, allow_rooftop_fallback=allow_rooftop_fallback)
        if use_cs_scaling and "cs_ghi_ratio" in tr.columns:
            e_tr = e_tr * tr["cs_ghi_ratio"].to_numpy(dtype="float64")
        tr["u2_delta_prior"] = (
            u2_params["alpha"] * np.exp(-tr["horizon_h"].to_numpy(dtype="float64") / u2_params["tau_steps"]) * e_tr
        ).astype("float32")
        target_y = (
            tr["resid_target"].to_numpy(dtype="float64")
            if selected_mode == "u3_direct"
            else (tr["resid_target"] - tr["u2_delta_prior"]).to_numpy(dtype="float64")
        )
        for c in use_u3_cols:
            dt = tr[c].dtype
            if dt == "object" or str(dt) in ("string", "str") or isinstance(dt, pd.CategoricalDtype):
                cat_categories[c] = sorted(tr[c].dropna().astype(str).unique().tolist())

        x_tr = _apply_categories(tr, use_u3_cols, cat_categories)
        empty_va = x_tr.iloc[:0].copy()
        _, u3_model, n_it = fit_predict_lgb_with_retrain(
            x_tr,
            target_y,
            tr["date"],
            empty_va,
            params=params,
            max_estimators=max_estimators,
            early_stopping_rounds=early_stopping_rounds,
            retrain_scale=retrain_scale,
        )
        u3_final_iters = int(n_it)

    return {
        "model_stage": "stage07_4h_ultrashort_residual",
        "selected_mode": selected_mode,
        "coupling_mode": "oof_residual",
        "horizon_steps": int(horizon_steps),
        "train_end": str(t_end.date()),
        "n_train_rows": int(len(tr)),
        "feature_cols": use_u3_cols,
        "categorical_cols": list(cat_categories.keys()),
        "cat_categories": cat_categories,
        "rooftop_reference_stations": list(DEFAULT_ROOFTOP_REF_STATIONS),
        "tail_taper_start_h": tail_taper_start_h,
        "postprocess": {
            "daytime_elevation_deg": float(daytime_elevation_deg),
            "upper_ratio": float(upper_ratio),
        },
        "u2_params": u2_params,
        "u3_params": params if u3_model is not None else None,
        "u3_final_iters": int(u3_final_iters),
        "u3_model": u3_model,
    }


def predict_4h_bundle(
    bundle: dict[str, Any],
    rolling_df: pd.DataFrame,
    mode: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """使用训练或加载的 4h 模型包执行批量推理，返回 ``(delta_y_norm, pred_kw)``。"""
    use_mode = mode if mode is not None else str(bundle.get("selected_mode", "u2"))
    day_deg = float(bundle["postprocess"]["daytime_elevation_deg"])
    up_ratio = float(bundle["postprocess"]["upper_ratio"])
    taper_h = bundle.get("tail_taper_start_h")
    h_steps = int(bundle.get("horizon_steps", 16))

    if use_mode == "u2":
        return predict_u2_exp_decay(
            rolling_df,
            bundle["u2_params"],
            daytime_elevation_deg=day_deg,
            upper_ratio=up_ratio,
            tail_taper_start_h=taper_h,
            horizon_steps=h_steps,
        )

    if bundle.get("u3_model") is None:
        raise ValueError(f"当前 4h 模型包未包含 U3 模型，无法以 mode={use_mode!r} 推理")

    # 关键修复（P1-4）：构造 U3_hybrid 输入特征 u2_delta_prior 与残差基底时严禁提前施加末步收尾，
    # 确保训练/推理分布 100% 一致，且余弦收尾权重仅在最终 apply_4h_residual_to_power 施加一次
    d_u2_raw, _ = predict_u2_exp_decay(
        rolling_df,
        bundle["u2_params"],
        daytime_elevation_deg=day_deg,
        upper_ratio=up_ratio,
        tail_taper_start_h=None,
        horizon_steps=h_steps,
    )

    df_in = rolling_df.copy()
    if "u2_delta_prior" in bundle["feature_cols"] and "u2_delta_prior" not in df_in.columns:
        df_in["u2_delta_prior"] = d_u2_raw

    active_m = (~df_in["is_night"].to_numpy(dtype=bool)) & df_in["has_any_rt_signal"].to_numpy(dtype=bool)
    raw_delta = d_u2_raw.astype("float64").copy() if use_mode == "u3_hybrid" else np.zeros(len(df_in), dtype="float64")
    if active_m.any():
        x_act = _apply_categories(
            df_in.loc[active_m],
            bundle["feature_cols"],
            bundle["cat_categories"],
        )
        lgb_pred = np.asarray(bundle["u3_model"].predict(x_act), dtype="float64")
        if use_mode == "u3_hybrid":
            raw_delta[active_m] = raw_delta[active_m] + lgb_pred
        else:
            raw_delta[active_m] = lgb_pred

    return apply_4h_residual_to_power(
        df_in,
        raw_delta,
        daytime_elevation_deg=day_deg,
        upper_ratio=up_ratio,
        tail_taper_start_h=taper_h,
        horizon_steps=h_steps,
    )


def save_model_4h_registry(
    bundle: dict[str, Any],
    registry_dir: Path,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """将 4h 生产模型参数（``U2`` 解析参数 + 可选伴随 ``U3`` 模型）持久化到 ``models/registry/model_4h/``。"""
    out_dir = Path(registry_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    u3_file = None
    if bundle.get("u3_model") is not None:
        u3_file = "U3_companion_lgb.joblib"
        joblib.dump(bundle["u3_model"], out_dir / u3_file)

    metadata = {
        "model_stage": bundle["model_stage"],
        "selected_mode": bundle["selected_mode"],
        "coupling_mode": bundle["coupling_mode"],
        "horizon_steps": bundle["horizon_steps"],
        "train_end": bundle["train_end"],
        "n_train_rows": bundle["n_train_rows"],
        "feature_cols": bundle["feature_cols"],
        "categorical_cols": bundle["categorical_cols"],
        "cat_categories": bundle["cat_categories"],
        "rooftop_reference_stations": bundle["rooftop_reference_stations"],
        "tail_taper_start_h": bundle.get("tail_taper_start_h"),
        "postprocess": bundle["postprocess"],
        "u2_params": bundle["u2_params"],
        "u3_params": bundle.get("u3_params"),
        "u3_final_iters": bundle.get("u3_final_iters", 0),
        "u3_model_file": u3_file,
    }
    if extra_metadata:
        metadata["benchmark_summary"] = extra_metadata

    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out_dir


def load_model_4h_registry(registry_dir: Path) -> dict[str, Any]:
    """从 ``models/registry/model_4h/`` 加载已注册的 4h 生产模型包。"""
    in_dir = Path(registry_dir)
    meta = json.loads((in_dir / "metadata.json").read_text(encoding="utf-8"))
    u3_mdl = joblib.load(in_dir / meta["u3_model_file"]) if meta.get("u3_model_file") else None
    return {
        **meta,
        "u3_model": u3_mdl,
    }
