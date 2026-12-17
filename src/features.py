# -*- coding: utf-8 -*-
"""24h 光伏预测 Clean23 特征工程模块（与 main 分支训练代码 100% 一致）。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pvlib

from . import config

# 阶段 05 最终锁定的 23 维核心生产特征（线上气象仅需 ssrd / tcc / t2m / ws10m）
CLEAN23_COLS = [
    "ssrd_kt",
    "tcc",
    "t2m_c",
    "ws10m",
    "solar_elevation",
    "solar_azimuth",
    "cs_ghi",
    "kt_ec",
    "t_cell_faiman",
    "eff_ghi_temp_adj",
    "ssrd_kt_lag4",
    "ssrd_kt_lead4",
    "ssrd_kt_lag8",
    "ssrd_kt_lead8",
    "ssrd_kt_ramp_2h",
    "kt_ec_roll_mean_9",
    "kt_ec_roll_std_9",
    "kt_ec_roll_mean_25",
    "tcc_roll_mean_25",
    "area_group",
    "inverter_model",
    "day_of_year",
    "station_id",
]

CATEGORICAL_COLS = ["station_id", "area_group", "inverter_model"]


def compute_faiman_cell_temp(
    irradiance_wm2: np.ndarray,
    t2m_c: np.ndarray,
    ws10m: np.ndarray,
    microclimate_bias_c: float = config.MICROCLIMATE_DAYTIME_TEMP_BIAS_C,
) -> np.ndarray:
    """基于 pvlib Faiman 传热公式构造组件电池温度代理特征（含 +2.06 °C 园区白天热岛偏置）。"""
    t_air = np.asarray(t2m_c, dtype="float64") + microclimate_bias_c
    ws = np.clip(np.asarray(ws10m, dtype="float64"), 0.0, 30.0)
    irr = np.clip(np.asarray(irradiance_wm2, dtype="float64"), 0.0, 1500.0)
    t_cell = pvlib.temperature.faiman(poa_global=irr, temp_air=t_air, wind_speed=ws)
    return np.asarray(t_cell, dtype="float64")


def add_24h_static_and_context_features(
    df: pd.DataFrame,
    microclimate_bias_c: float = config.MICROCLIMATE_DAYTIME_TEMP_BIAS_C,
    require_context_buffer: bool = False,
) -> pd.DataFrame:
    """构造 F1 水平面物理派生、F2 纯气象前后文滑窗及 F3 静态/季节特征。"""
    out = df.copy()

    # F1：Faiman 组件温度与温度折减辐照交互特征
    tc_ghi = compute_faiman_cell_temp(
        out["ssrd_kt"].to_numpy(dtype="float64"),
        out["t2m_c"].to_numpy(dtype="float64"),
        out["ws10m"].to_numpy(dtype="float64"),
        microclimate_bias_c=microclimate_bias_c,
    )
    out["t_cell_faiman"] = tc_ghi.astype("float32")
    out["eff_ghi_temp_adj"] = (
        out["ssrd_kt"].to_numpy(dtype="float64") * (1.0 - 0.004 * (tc_ghi - 25.0))
    ).astype("float32")

    # F2：在严格等步长 15min 连续时间轴上计算气象前后文
    w_ts = (
        out[["timestamp", "ssrd_kt", "kt_ec", "tcc"]]
        .drop_duplicates("timestamp")
        .sort_values("timestamp")
        .set_index("timestamp")
    )
    w_ts.index = pd.to_datetime(w_ts.index)

    if len(w_ts) > 1:
        full_15m_grid = pd.date_range(w_ts.index.min(), w_ts.index.max(), freq="15min", name="timestamp")
        if require_context_buffer:
            if len(full_15m_grid) < 25:
                raise ValueError(
                    f"F2 上下文特征需要至少 25 步（6 小时）气象缓冲，当前仅 {len(full_15m_grid)} 步"
                )
            if len(w_ts) != len(full_15m_grid):
                raise ValueError(
                    f"气象时间戳存在 {len(full_15m_grid) - len(w_ts)} 个 15min 断档"
                )
        w_grid = w_ts.reindex(full_15m_grid)
    else:
        if require_context_buffer:
            raise ValueError("F2 上下文特征需要至少 25 步（6 小时）气象缓冲，当前不足 2 步")
        w_grid = w_ts

    def _edge_shift(series: pd.Series, periods: int) -> pd.Series:
        shifted = series.shift(periods)
        n = len(shifted)
        k = min(abs(periods), n)
        if k > 0 and periods > 0:
            edge_val = series.iloc[:k].dropna()
            if len(edge_val) > 0:
                shifted.iloc[:k] = shifted.iloc[:k].fillna(float(edge_val.iloc[0]))
        elif k > 0 and periods < 0:
            edge_val = series.iloc[n - k :].dropna()
            if len(edge_val) > 0:
                shifted.iloc[n - k :] = shifted.iloc[n - k :].fillna(float(edge_val.iloc[-1]))
        return shifted.astype("float32")

    ctx = pd.DataFrame(index=w_grid.index)
    ctx["ssrd_kt_lag4"] = _edge_shift(w_grid["ssrd_kt"], 4)
    ctx["ssrd_kt_lead4"] = _edge_shift(w_grid["ssrd_kt"], -4)
    ctx["ssrd_kt_lag8"] = _edge_shift(w_grid["ssrd_kt"], 8)
    ctx["ssrd_kt_lead8"] = _edge_shift(w_grid["ssrd_kt"], -8)
    ctx["ssrd_kt_ramp_2h"] = (ctx["ssrd_kt_lead4"] - ctx["ssrd_kt_lag4"]).astype("float32")
    ctx["kt_ec_roll_mean_9"] = w_grid["kt_ec"].rolling(9, center=True, min_periods=1).mean().astype("float32")
    ctx["kt_ec_roll_std_9"] = w_grid["kt_ec"].rolling(9, center=True, min_periods=1).std().fillna(0.0).astype("float32")
    ctx["kt_ec_roll_mean_25"] = w_grid["kt_ec"].rolling(25, center=True, min_periods=1).mean().astype("float32")
    ctx["tcc_roll_mean_25"] = w_grid["tcc"].rolling(25, center=True, min_periods=1).mean().astype("float32")

    ts_ser = pd.to_datetime(out["timestamp"])
    for col in ctx.columns:
        out[col] = ts_ser.map(ctx[col])

    # F3：年积日
    out["day_of_year"] = ts_ser.dt.day_of_year.astype("int16")

    for col in CATEGORICAL_COLS:
        if col in out.columns:
            out[col] = out[col].astype("category")

    return out
