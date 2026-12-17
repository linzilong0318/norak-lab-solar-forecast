# -*- coding: utf-8 -*-
"""天文几何计算与小时级气象 1h -> 15min 物理相位对齐模块（与训练侧 100% 同源）。

核心工程约定：
1. 全局唯一时间网格为左端点标注 ``[t, t + 15min)``，对应物理区间中点为 ``t + 7.5 min``；
2. 通量类（``ssrd``）平移 ``-37.5 min`` 并做晴空指数 ``kt`` 插值（``max_gap_minutes=90.0`` 严禁跨夜插值）；
3. 状态量（``t2m / ws10m / tcc``）平移 ``-30.0 min`` 做有界时间线性插值；
4. 自动兼容 ``t2m`` 开尔文（K）与摄氏度（°C）、以及 ``tcc`` 比例（[0, 1]）与百分比（[0, 100]）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pvlib

from . import config

FLUX_COLS = ("ssrd", "tp", "sf")
STATE_COLS = ("t2m_c", "sp_kpa", "rh", "ws10m", "tcc")


def compute_astro_table(
    grid: pd.DatetimeIndex,
    latitude: float = config.SITE_LATITUDE,
    longitude: float = config.SITE_LONGITUDE,
    timezone: str = config.SITE_TIMEZONE,
    altitude_m: float = config.SITE_ALTITUDE_M,
) -> pd.DataFrame:
    """在每个 15 分钟左对齐区间的物理中点 ``t + 7.5 min`` 计算确定性天文与 Ineichen 晴空基准。"""
    mid_times_tz = (grid + pd.Timedelta(minutes=config.ASTRO_MIDPOINT_OFFSET_MIN)).tz_localize(timezone)
    location = pvlib.location.Location(
        latitude=latitude,
        longitude=longitude,
        tz=timezone,
        altitude=altitude_m,
    )
    solpos = location.get_solarposition(mid_times_tz)
    clearsky = location.get_clearsky(mid_times_tz, model="ineichen")

    astro_df = pd.DataFrame(
        {
            "solar_elevation": solpos["apparent_elevation"].values.astype("float32"),
            "solar_azimuth": solpos["azimuth"].values.astype("float32"),
            "cs_ghi": clearsky["ghi"].clip(lower=0.0).values.astype("float32"),
        },
        index=grid,
    )
    astro_df.index.name = "timestamp"
    astro_df["is_daytime_astro"] = astro_df["solar_elevation"] > config.DAYTIME_ELEVATION_DEG
    return astro_df


def _interp_shifted(
    df_h: pd.DataFrame,
    cols: list[str],
    shift_min: float,
    target_grid: pd.DatetimeIndex,
    limit: int = 4,
    max_gap_minutes: float | None = config.KT_MAX_GAP_MINUTES,
) -> pd.DataFrame:
    """将小时节点平移 ``shift_min`` 分钟后，做有界内部时间线性插值（阻断跨夜与长断档外推）。"""
    present = [c for c in cols if c in df_h.columns]
    sub = df_h[present].copy()
    sub.index = sub.index + pd.Timedelta(minutes=shift_min)
    union_idx = sub.index.union(target_grid)
    reindexed = sub.reindex(union_idx)
    interped = reindexed.interpolate(method="time", limit=limit, limit_area="inside")

    if max_gap_minutes is not None and len(present) > 0:
        max_gap = pd.Timedelta(minutes=max_gap_minutes)
        for col in present:
            valid_idx = reindexed[col].dropna().index
            if len(valid_idx) == 0:
                continue
            ts_valid = pd.Series(valid_idx, index=valid_idx)
            prev_ts = ts_valid.reindex(union_idx, method="ffill")
            next_ts = ts_valid.reindex(union_idx, method="bfill")
            in_valid_span = (
                prev_ts.notna()
                & next_ts.notna()
                & ((next_ts - prev_ts) <= max_gap)
            )
            interped[col] = interped[col].where(in_valid_span, np.nan)

    return interped.reindex(target_grid)


def align_hourly_weather_to_15min(
    hourly_df: pd.DataFrame,
    astro_df: pd.DataFrame,
    flux_shift_min: float = config.FLUX_SHIFT_MIN,
    state_shift_min: float = config.STATE_SHIFT_MIN,
) -> pd.DataFrame:
    """将小时级气象数据（仅需 ssrd / tcc / t2m / ws10m）物理对齐升频至 15 分钟左对齐网格。"""
    target_grid = astro_df.index
    df_h = hourly_df.sort_index().copy()

    # 1) 单位统一标准化
    work = pd.DataFrame(index=df_h.index)
    if "t2m" in df_h.columns:
        t_num = pd.to_numeric(df_h["t2m"], errors="coerce")
        t_med = float(t_num.dropna().median()) if t_num.notna().any() else 20.0
        work["t2m_c"] = t_num - 273.15 if t_med > 100.0 else t_num
    if "sp" in df_h.columns:
        sp_num = pd.to_numeric(df_h["sp"], errors="coerce")
        sp_med = float(sp_num.dropna().median()) if sp_num.notna().any() else 101325.0
        work["sp_kpa"] = (
            sp_num / 1000.0
            if sp_med > 2000.0
            else (sp_num / 10.0 if sp_med > 200.0 else sp_num)
        )
    if "tcc" in df_h.columns:
        tcc_num = pd.to_numeric(df_h["tcc"], errors="coerce")
        tcc_max = float(tcc_num.dropna().max()) if tcc_num.notna().any() else 0.0
        # 内网天气接口 tcc 单位为 [0, 1)；若遇到百分比 [0, 100] 则自动归一到 [0, 1]
        work["tcc"] = tcc_num / 100.0 if tcc_max > 1.5 else tcc_num
    for col in ("rh", "ws10m", "ssrd", "tp", "sf"):
        if col in df_h.columns:
            work[col] = pd.to_numeric(df_h[col], errors="coerce")

    flux_cols = [c for c in FLUX_COLS if c in work.columns]
    state_cols = [c for c in STATE_COLS if c in work.columns]

    # 2) 按物理属性做相位偏移线性插值
    flux_lin = _interp_shifted(work, flux_cols, flux_shift_min, target_grid)
    state_lin = _interp_shifted(work, state_cols, state_shift_min, target_grid)

    # 3) 晴空指数 kt 物理插值重构 ssrd_kt（max_gap_minutes=90 阻断跨夜插值）
    cs_ghi = astro_df["cs_ghi"].astype("float64")
    cs_h_back = cs_ghi.rolling(window=4, min_periods=4).mean().shift(1).reindex(work.index)

    kt_h = pd.Series(np.nan, index=work.index, dtype="float64")
    valid_sun_h = (cs_h_back >= 30.0) & work["ssrd"].notna()
    kt_h.loc[valid_sun_h] = (work.loc[valid_sun_h, "ssrd"] / cs_h_back.loc[valid_sun_h]).clip(0.0, 1.25)

    kt_15m = _interp_shifted(
        kt_h.to_frame("kt_h"),
        ["kt_h"],
        flux_shift_min,
        target_grid,
        max_gap_minutes=config.KT_MAX_GAP_MINUTES,
    )["kt_h"]

    ssrd_kt = (kt_15m * cs_ghi).copy()
    low_sun_fill = ssrd_kt.isna() & flux_lin["ssrd"].notna() & (cs_ghi > 0.0)
    ssrd_kt.loc[low_sun_fill] = flux_lin.loc[low_sun_fill, "ssrd"].clip(lower=0.0)

    ec_ssrd_avail = flux_lin["ssrd"].notna()
    ssrd_kt = ssrd_kt.where(ec_ssrd_avail, np.nan)
    ssrd_kt.loc[ec_ssrd_avail & (cs_ghi <= 0.0)] = 0.0
    ssrd_kt = ssrd_kt.clip(lower=0.0)

    kt_ec = pd.Series(np.nan, index=target_grid, dtype="float64")
    day_cs_mask = (cs_ghi >= 10.0) & ssrd_kt.notna()
    kt_ec.loc[day_cs_mask] = (ssrd_kt.loc[day_cs_mask] / cs_ghi.loc[day_cs_mask]).clip(0.0, 1.25)
    kt_ec.loc[(cs_ghi < 10.0) & ssrd_kt.notna()] = 0.0

    # 4) 组装输出表
    out = pd.DataFrame(index=target_grid)
    out.index.name = "timestamp"
    out["ssrd_kt"] = ssrd_kt.astype("float32")
    out["ssrd_lin"] = flux_lin["ssrd"].clip(lower=0.0).astype("float32")
    out["kt_ec"] = kt_ec.astype("float32")

    for col in state_cols:
        out[col] = state_lin[col].astype("float32")
    if "tcc" in out.columns:
        out["tcc"] = out["tcc"].clip(0.0, 1.0)
    if "ws10m" in out.columns:
        out["ws10m"] = out["ws10m"].clip(lower=0.0)

    out["is_ec_weather_available"] = out["t2m_c"].notna()
    out["is_ec_ssrd_missing"] = out["ssrd_kt"].isna()
    return out


def build_aligned_weather_and_astro(
    hourly_df: pd.DataFrame,
    grid_start: pd.Timestamp,
    grid_end: pd.Timestamp,
) -> pd.DataFrame:
    """围绕目标 15 分钟窗构造带前缀缓冲的天文基准与对齐气象表，确保首整点 ``cs_h_back`` 完整。"""
    df_h = hourly_df.sort_index()
    if len(df_h) == 0:
        raise ValueError("小时级气象数据为空，无法对齐至 15 分钟网格")

    # 往前多算 1 小时天文基准，保证 hourly_df 最早整点的 [H-1, H] 4 格晴空均值非空
    astro_start = min(grid_start, df_h.index.min() - pd.Timedelta(hours=1))
    astro_end = max(grid_end, df_h.index.max())
    full_grid = pd.date_range(astro_start, astro_end, freq="15min", name="timestamp")

    astro_full = compute_astro_table(full_grid)
    weather_full = align_hourly_weather_to_15min(df_h, astro_full)

    merged = astro_full.join(weather_full, how="inner")
    merged = merged.loc[(merged.index >= grid_start) & (merged.index <= grid_end)].copy()
    merged["is_night"] = ~merged["is_daytime_astro"]
    return merged
