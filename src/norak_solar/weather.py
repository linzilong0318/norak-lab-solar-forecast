"""天文几何计算、ECMWF IFS / 商业 EC HRES 气象 1h→15min 物理对齐与场站传感器清洗模块。

核心工程约定：
1. 全局唯一时间网格为左端点标注 [t, t + 15min)，对应物理区间中点为 t + 7.5 min；
2. 离线清洗与未来线上商业版 EC HRES 推理共用 `align_hourly_weather_to_15min`，
   保证单位转换、相位偏移与晴空指数 kt 插值口径 100% 一致；
3. 云量特征仅保留总云量 `tcc`，严禁引入商业接口不提供的 `direct / diffuse` 或弃用的 `lcc / mcc / hcc`。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pvlib

from .config import read_table

# 参与对齐的小时级白名单气象列（通量类 vs 状态类）
FLUX_COLS = ("ssrd", "tp", "sf")
STATE_COLS = ("t2m_c", "sp_kpa", "rh", "ws10m", "tcc")


def build_master_grid(
    start: str = "2025-01-01 00:00:00",
    end: str = "2026-11-30 23:45:00",
    freq: str = "15min",
) -> pd.DatetimeIndex:
    """生成全局统一 15 分钟左对齐时间轴 [t, t+15min)（北京时间无时区后缀）。"""
    return pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq=freq, name="timestamp")


def compute_astro_table(
    grid: pd.DatetimeIndex,
    latitude: float,
    longitude: float,
    timezone: str = "Asia/Shanghai",
    altitude_m: float = 5.0,
) -> pd.DataFrame:
    """基于精确场站坐标，在每个 15 分钟区间的物理中点 (t + 7.5 min) 计算确定性天文与晴空基准。

    输出字段说明：
        solar_elevation : 视太阳高度角 (°)，> 0° 判定为天文白天
        solar_azimuth   : 太阳方位角 (°)，正北=0°、正东=90°、正南=180°、正西=270°
        cs_ghi          : pvlib Ineichen 理论无云晴空水平总辐射 (W/m²)
        is_daytime_astro: 天文白天布尔标记 (solar_elevation > 0°)
    """
    # 左对齐区间 [t, t+15m) 的物理中点是 t + 7.5 min，避免早晚产生 7.5 分钟系统偏差
    mid_times_tz = (grid + pd.Timedelta(minutes=7.5)).tz_localize(timezone)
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
    astro_df["is_daytime_astro"] = astro_df["solar_elevation"] > 0.0
    return astro_df


def load_external_ifs_hourly(path: Path) -> pd.DataFrame:
    """读取 data/external/ 中归档的 Open-Meteo ECMWF IFS 小时级数据（已统一为商业 EC HRES 单位）。"""
    df = read_table(path, index_col="timestamp")
    return df.sort_index()


def build_day1_weather_hourly(
    ifs9km_day1_path: Path,
    ifs025_day1_path: Path,
    prepend_early_history: bool = True,
) -> pd.DataFrame:
    """构建完整小时级 Day-1 真实历史预报序列，并透明标记 0.25° 补齐段。

    处理步骤：
    1. 加载原生 9 km Day-1 预报（`2025-10-01 ~ 2026-12-02`），用同期 0.25° Day-1 填补内部少量非辐射缺口
       （如 `2026-03-26 ~ 04-10` 共 17 天温压风缺失）；
    2. 当 ``prepend_early_history=True``（默认）时，将 `2025-10-01` 之前的早期训练段（`2025-04-20 ~ 09-30`）
       用 0.25° Day-1 拼接补齐，并写入布尔列 ``is_ifs025_fallback``。
       注：全部 6 折 CV 验证窗（`2025-12` 起）与 36 天 Holdout 均 100% 处于 9 km Day-1 覆盖期内。
    """
    d9 = load_external_ifs_hourly(ifs9km_day1_path).copy()
    d25_full = load_external_ifs_hourly(ifs025_day1_path).copy()
    d25_aligned = d25_full.reindex(d9.index)

    fill_cols = ["ssrd", "t2m", "sp", "rh", "ws10m", "tcc", "tp"]
    any_filled = pd.Series(False, index=d9.index)
    for col in fill_cols:
        if col in d9.columns and col in d25_aligned.columns:
            miss = d9[col].isna() & d25_aligned[col].notna()
            d9.loc[miss, col] = d25_aligned.loc[miss, col]
            any_filled |= miss
    if "sf" in d9.columns:
        d9["sf"] = d9["sf"].fillna(0.0)
    d9["is_ifs025_fallback"] = any_filled.astype(bool)

    if not prepend_early_history:
        d9.index.name = "timestamp"
        return d9

    if "sf" in d25_full.columns:
        d25_full["sf"] = d25_full["sf"].fillna(0.0)
    d25_full["is_ifs025_fallback"] = True
    pre = d25_full.loc[d25_full.index < d9.index.min()]
    out = pd.concat([pre, d9], axis=0).sort_index()
    out.index.name = "timestamp"
    return out


def _interp_shifted(
    df_h: pd.DataFrame,
    cols: list[str],
    shift_min: float,
    target_grid: pd.DatetimeIndex,
    limit: int = 4,
    max_gap_minutes: float | None = 90.0,
) -> pd.DataFrame:
    """将小时节点整体平移 ``shift_min`` 分钟后，做有界内部时间线性插值（严禁跨越尾部缺失或跨夜长缺口外推）。

    当 ``max_gap_minutes`` 不为 None 时（默认 90 分钟 = 1.5 小时），仅在相邻有效小时节点间距
    ``<= max_gap_minutes`` 的短区间内插值，彻底阻断 ``kt_h`` 在日落至次日日出跨夜期间线性插值引入的未来泄漏。
    """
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
            # 精确命中有效节点本身或落于相邻有效节点间距 <= max_gap 内部时保留，跨夜/长断档一律置 NaN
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
    flux_shift_min: float = -37.5,
    state_shift_min: float = -30.0,
) -> pd.DataFrame:
    """将小时级气象数据（商业 EC HRES 或 Open-Meteo 存档）物理对齐升频至 15 分钟左对齐网格。

    输入字段标准单位（商业 EC HRES 口径，函数内亦兼容已转好的 °C/kPa）：
      - t2m   : 开尔文 K（自动减 273.15 转为 t2m_c °C）
      - sp    : 帕斯卡 Pa（自动除 1000 转为 sp_kpa kPa）
      - rh/tcc: 比例 [0, 1]（云量仅保留总云量 tcc，严格剔除 lcc/mcc/hcc）
      - ws10m : 10 米风速 m/s
      - ssrd  : 前一小时 [H-1, H] 平均地表向下短波总辐射 W/m²（物理等价于 GHI）
      - tp/sf : 小时累计降水量/降雪量 mm/h

    晴空指数 kt 物理升频原理：
      直接对小时辐射 ssrd 做线性插值会在正午削平钟形曲线、在日出日落引入形变；
      先除以同小时 [H-1, H] 理论晴空均值得到无量纲晴空指数 kt_h = ssrd / cs_ghi_h，
      对平缓变化的 kt_h 在 15 分钟网格插值后再乘回 15 分钟理论晴空辐射 cs_ghi(t)，即可高保真重构日内钟形辐射曲线。
    """
    target_grid = astro_df.index
    df_h = hourly_df.sort_index().copy()

    # 1) 单位统一标准化（仅提取允许建模的白名单字段，自动屏蔽 lcc/mcc/hcc 与 direct/diffuse）
    work = pd.DataFrame(index=df_h.index)
    if "t2m" in df_h.columns:
        t_med = float(df_h["t2m"].dropna().median()) if df_h["t2m"].notna().any() else 290.0
        work["t2m_c"] = df_h["t2m"] - 273.15 if t_med > 100.0 else df_h["t2m"]
    if "sp" in df_h.columns:
        sp_med = float(df_h["sp"].dropna().median()) if df_h["sp"].notna().any() else 101325.0
        work["sp_kpa"] = (
            df_h["sp"] / 1000.0
            if sp_med > 2000.0
            else (df_h["sp"] / 10.0 if sp_med > 200.0 else df_h["sp"])
        )
    for col in ("rh", "ws10m", "tcc", "ssrd", "tp", "sf"):
        if col in df_h.columns:
            work[col] = pd.to_numeric(df_h[col], errors="coerce")

    flux_cols = [c for c in FLUX_COLS if c in work.columns]
    state_cols = [c for c in STATE_COLS if c in work.columns]

    # 2) 按物理属性分别做相位偏移线性插值（通量 -37.5m，状态量 -30.0m）
    flux_lin = _interp_shifted(work, flux_cols, flux_shift_min, target_grid)
    state_lin = _interp_shifted(work, state_cols, state_shift_min, target_grid)

    # 3) 晴空指数 kt 物理插值重构 ssrd_kt（max_gap_minutes=90 严格阻断日落向次日日出跨夜插值）
    cs_ghi = astro_df["cs_ghi"].astype("float64")
    # 计算每个整点 H:00 对应的前一小时 [H-1:00, H-1:15, H-1:30, H-1:45] 4 格晴空均值
    cs_h_back = cs_ghi.rolling(window=4, min_periods=4).mean().shift(1).reindex(work.index)

    kt_h = pd.Series(np.nan, index=work.index, dtype="float64")
    valid_sun_h = (cs_h_back >= 30.0) & work["ssrd"].notna()
    kt_h.loc[valid_sun_h] = (work.loc[valid_sun_h, "ssrd"] / cs_h_back.loc[valid_sun_h]).clip(0.0, 1.25)

    kt_15m = _interp_shifted(
        kt_h.to_frame("kt_h"),
        ["kt_h"],
        flux_shift_min,
        target_grid,
        max_gap_minutes=90.0,
    )["kt_h"]

    ssrd_kt = (kt_15m * cs_ghi).copy()
    # 日出/日落低高度角处（小时晴空 < 30 但当刻 cs_ghi > 0），回退到对齐后的线性辐射 ssrd_lin
    low_sun_fill = ssrd_kt.isna() & flux_lin["ssrd"].notna() & (cs_ghi > 0.0)
    ssrd_kt.loc[low_sun_fill] = flux_lin.loc[low_sun_fill, "ssrd"].clip(lower=0.0)

    # 严格保护缺失尾部：仅在气象有效且夜间（cs_ghi <= 0）时置 0，原始缺失段保持 NaN
    ec_ssrd_avail = flux_lin["ssrd"].notna()
    ssrd_kt = ssrd_kt.where(ec_ssrd_avail, np.nan)
    ssrd_kt.loc[ec_ssrd_avail & (cs_ghi <= 0.0)] = 0.0
    ssrd_kt = ssrd_kt.clip(lower=0.0)

    # 同步导出 15 分钟大气晴空透射率 kt_ec = ssrd_kt / cs_ghi
    kt_ec = pd.Series(np.nan, index=target_grid, dtype="float64")
    day_cs_mask = (cs_ghi >= 10.0) & ssrd_kt.notna()
    kt_ec.loc[day_cs_mask] = (ssrd_kt.loc[day_cs_mask] / cs_ghi.loc[day_cs_mask]).clip(0.0, 1.25)
    kt_ec.loc[(cs_ghi < 10.0) & ssrd_kt.notna()] = 0.0

    # 4) 组装输出表并显式标注气象可用性与补缺标志
    out = pd.DataFrame(index=target_grid)
    out.index.name = "timestamp"
    out["ssrd_kt"] = ssrd_kt.astype("float32")
    out["ssrd_lin"] = flux_lin["ssrd"].clip(lower=0.0).astype("float32")
    out["kt_ec"] = kt_ec.astype("float32")
    out["tp_lin"] = flux_lin["tp"].clip(lower=0.0).astype("float32") if "tp" in flux_lin else np.float32(0.0)
    out["sf_lin"] = flux_lin["sf"].clip(lower=0.0).astype("float32") if "sf" in flux_lin else np.float32(0.0)

    for col in state_cols:
        out[col] = state_lin[col].astype("float32")
    if "rh" in out.columns:
        out["rh"] = out["rh"].clip(0.0, 1.0)
    if "tcc" in out.columns:
        out["tcc"] = out["tcc"].clip(0.0, 1.0)
    if "ws10m" in out.columns:
        out["ws10m"] = out["ws10m"].clip(lower=0.0)

    out["is_ec_weather_available"] = out["t2m_c"].notna()
    out["is_ec_ssrd_missing"] = out["ssrd_kt"].isna()
    if "is_ifs025_fallback" in df_h.columns:
        fb = df_h["is_ifs025_fallback"].reindex(target_grid, method="ffill").fillna(False)
        out["is_ifs025_fallback"] = fb.astype(bool)
    return out


def clean_env_sensor_csv(
    path: Path,
    master_grid: pd.DatetimeIndex,
    shift_min: float = -15.0,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """清洗场站环境传感器 CSV 并前移 -15 min（右对齐转左对齐），仅用于离线标定园区白天热岛温差。

    清洗规则：
      1. 清理末尾多余空列并丢弃 82.7% 坏死锁死的 humidity 列；
      2. 剔除 Modbus 寄存器溢出尖峰：温度限幅 [-15, 50]°C，气压限幅 [95, 106] kPa；
      3. 标记 2000 W/m² 硬件量程饱和点。
    """
    sen_raw = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    sen_raw = sen_raw.drop(columns=[c for c in sen_raw.columns if c.startswith("Unnamed:")])
    for c in sen_raw.columns:
        if c != "timestamp":
            sen_raw[c] = pd.to_numeric(sen_raw[c].astype(str).str.strip(), errors="coerce")
    sen_raw["timestamp"] = pd.to_datetime(sen_raw["timestamp"].astype(str).str.strip())
    sen_raw = (
        sen_raw.sort_values("timestamp")
        .drop_duplicates("timestamp", keep="last")
        .set_index("timestamp")
    )

    sen_clean = sen_raw.drop(columns=[c for c in ("humidity",) if c in sen_raw.columns]).copy()

    n_temp_bad = int((sen_clean["temperature"].notna() & ~sen_clean["temperature"].between(-15, 50)).sum())
    n_pres_bad = int(
        (sen_clean["atmospheric_pressure"].notna() & ~sen_clean["atmospheric_pressure"].between(95, 106)).sum()
    )
    sen_clean.loc[~sen_clean["temperature"].between(-15, 50), "temperature"] = np.nan
    sen_clean.loc[~sen_clean["atmospheric_pressure"].between(95, 106), "atmospheric_pressure"] = np.nan

    for col in [
        "lighting",
        "instantaneous_rainfall",
        "last_hour_rainfall",
        "yesterday_rainfall",
        "direct_solar_radiation",
        "solar_scattered_radiation",
        "total_solar_radiation",
    ]:
        if col in sen_clean.columns:
            sen_clean[col] = sen_clean[col].clip(lower=0.0)

    # 原始传感器为右端点标注 (t-15m, t]，整体前移 15 分钟统一至左端点标注 [t, t+15m)
    sen_clean.index = sen_clean.index + pd.Timedelta(minutes=shift_min)
    sen_clean = sen_clean.reindex(master_grid)
    sen_clean.index.name = "timestamp"
    sen_clean["is_sensor_available"] = sen_clean["total_solar_radiation"].notna()
    sen_clean["is_sensor_rad_saturated"] = sen_clean["total_solar_radiation"] >= 1999.9

    float_cols = {c: "float32" for c in sen_clean.columns if sen_clean[c].dtype == "float64"}
    sen_clean = sen_clean.astype(float_cols)
    audit = {
        "n_temp_bad": n_temp_bad,
        "n_pres_bad": n_pres_bad,
        "n_rad_saturated": int(sen_clean["is_sensor_rad_saturated"].sum()),
    }
    return sen_clean, audit


def scan_phase_shifts(
    hourly_series: pd.Series,
    reference_15m: pd.Series,
    shifts: list[float] | None = None,
) -> pd.DataFrame:
    """对小时级气象序列扫描不同时间偏移量 (分钟) 并计算与 15 分钟实测基准的相关系数。

    未来接入商业版 EC HRES 实时预报接口时，直接调用本函数抽检 7~14 天数据即可确定其精确时间对齐偏移。
    """
    shifts = shifts or [15.0, 0.0, -7.5, -15.0, -22.5, -30.0, -37.5, -45.0, -52.5, -60.0]
    grid = reference_15m.index
    rows = []
    for sh in shifts:
        al = _interp_shifted(hourly_series.to_frame("v"), ["v"], sh, grid)["v"]
        rows.append({"shift_min": float(sh), "pearson_r": float(al.corr(reference_15m))})
    return pd.DataFrame(rows)
