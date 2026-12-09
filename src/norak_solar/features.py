"""24h 光伏预测特征工程注册表（F0/F1a/F1b/F2/F3）与折内等效 POA 倾角/方位角拟合模块。

本模块严格遵守商业版 EC HRES 字段白名单：
1. 云量仅使用总云量 ``tcc``（不使用 ``lcc / mcc / hcc``）。
2. 不依赖 Open-Meteo 独有的 ``direct_radiation / diffuse_radiation`` 字段；
   如需将水平面总辐照 ``ssrd_kt`` 分解为直射 DNI 与散射 DHI，离线与线上统一使用 ``pvlib.irradiance.erbs``。
3. 经过阶段 05 消融与剪枝验证，最终锁定的 23 维生产特征集为 :data:`CLEAN23_COLS`
   （线上商业 EC HRES 仅需 4 个核心气象字段：``ssrd, tcc, t2m, ws10m``）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pvlib
from scipy.optimize import minimize

# ==============================================================================
# 24h 短期基座模型各阶段候选特征清单
# ==============================================================================

# F0：最小物理气象 + 天文基线特征（7 维；与 station_id 组合后为 8 维）
F0_BASE_COLS = [
    "ssrd_kt",          # 经晴空指数 kt 插值还原的 15 分钟水平面总辐照 (W/m²)
    "tcc",              # 总云量 [0, 1]（商业 EC HRES 白名单唯一云量字段）
    "t2m_c",            # 2 米环境气温 (°C)
    "ws10m",            # 10 米风速 (m/s)
    "solar_elevation",  # 太阳高度角 (°)，基于 15 分钟区间中点 t+7.5min 计算
    "solar_azimuth",    # 太阳方位角 (°)，北=0°、东=90°、南=180°、西=270°
    "cs_ghi",           # Ineichen 晴空水平面总辐照理论上限 (W/m²)
]

# F1a：水平面光伏物理派生特征 + 辅助气象要素（6 维）
F1A_PHYSICS_COLS = [
    "kt_ec",             # 预报晴空指数 = ssrd_kt / cs_ghi，衡量云层透光率 [0, 1.3]
    "t_cell_faiman",     # Faiman 模型估算的组件电池背板温度 (°C)
    "eff_ghi_temp_adj",  # 温度折减后的等效水平面辐照 = ssrd_kt * [1 - 0.004 * (T_cell - 25)]
    "rh",                # 相对湿度 [0, 1]（阶段 05 剪枝中因置换贡献为负被剔除）
    "sp_kpa",            # 地面气压 (kPa)（阶段 05 剪枝中因置换贡献为负被剔除）
    "tp_lin",            # 降水量 (mm/h)（阶段 05 剪枝中因样本稀疏、负贡献被剔除）
]

# F1b：斜面 POA 辐照特征（3 维；阶段 04 折内拟合证实 7 台逆变器等效倾角 ≈ 0°~0.8°，阶段 05 跳过）
F1B_POA_COLS = [
    "poa_est",           # 基于拟合等效倾角/方位角与 Hay-Davies 模型推算的斜面总辐照 (W/m²)
    "cos_aoi_est",       # 太阳光线入射角余弦 cos(AOI)，截断于 [0, 1]
    "eff_poa_temp_adj",  # 温度折减后的等效斜面辐照 (W/m²)
]

# F2：纯气象预报时间上下文特征（9 维，严禁触碰目标功率，仅在预报序列内部做对称滑窗）
F2_CONTEXT_COLS = [
    "ssrd_kt_lag4",      # 目标时刻前 1 小时（4 步）的预报辐照 (W/m²)
    "ssrd_kt_lead4",     # 目标时刻后 1 小时（4 步）的预报辐照 (W/m²)
    "ssrd_kt_lag8",      # 目标时刻前 2 小时（8 步）的预报辐照 (W/m²)
    "ssrd_kt_lead8",     # 目标时刻后 2 小时（8 步）的预报辐照 (W/m²)
    "ssrd_kt_ramp_2h",   # 跨度 2 小时的预报辐照爬坡速率 = lead4 - lag4 (W/m²)
    "kt_ec_roll_mean_9", # 以目标时刻为中心的 ±1 小时（9 步）平均晴空指数
    "kt_ec_roll_std_9",  # 以目标时刻为中心的 ±1 小时（9 步）晴空指数标准差（刻画碎云波动）
    "kt_ec_roll_mean_25",# 以目标时刻为中心的 ±3 小时（25 步）平均晴空指数（刻画半日天气型）
    "tcc_roll_mean_25",  # 以目标时刻为中心的 ±3 小时（25 步）平均总云量
]

# F3：静态设备属性与季节/昼夜交互特征（4 维）
F3_STATIC_INTERACTION_COLS = [
    "area_group",        # 物理区域分组（楼顶 / 停车场南 / 停车场北）
    "inverter_model",    # 逆变器机型档位（rooftop_new_120kw / rooftop_150kw / parking_30kw）
    "day_of_year",       # 年积日（1~366），用于捕捉冬季厂房/遮挡导致的季节性效率变化
    "is_afternoon",      # 午后指示位（solar_azimuth >= 180°）（阶段 05 剪枝中被剔除）
]

# 阶段 05 最终锁定的 23 维核心生产特征（Clean23：从 27 维中剔除 rh, sp_kpa, tp_lin, is_afternoon）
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

# 需要转为 pandas category 类型的离散特征列（供 LightGBM / CatBoost 原生类别分裂）
CATEGORICAL_COLS = ["station_id", "area_group", "inverter_model"]


def compute_erbs_decomposition(
    weather_astro_df: pd.DataFrame,
) -> pd.DataFrame:
    """利用 pvlib Erbs 经验模型将水平面总辐照 ``ssrd_kt`` 分解为直射 DNI 与散射 DHI。

    由于商业版 EC HRES 仅提供水平面总辐照 ``ssrd``（不提供 direct/diffuse），
    使用 Erbs 模型可确保离线训练与线上推理 100% 口径一致。

    返回包含 ``dni_erbs``、``dhi_erbs`` 和大气顶法向日地外辐照 ``dni_extra`` 的 DataFrame。
    """
    ts = (
        pd.to_datetime(weather_astro_df["timestamp"])
        if "timestamp" in weather_astro_df.columns
        else pd.to_datetime(weather_astro_df.index)
    )
    doy = ts.dt.day_of_year if isinstance(ts, pd.Series) else ts.day_of_year

    ghi = np.asarray(weather_astro_df["ssrd_kt"], dtype="float64")
    zen = np.asarray(weather_astro_df["solar_zenith"], dtype="float64")
    doy_arr = np.asarray(doy, dtype="int32")

    # Erbs 模型基于水平面晴空指数估计散射占比，进而解出法向直射 DNI 与水平散射 DHI
    erbs = pvlib.irradiance.erbs(ghi=ghi, zenith=zen, datetime_or_doy=doy_arr)
    dni_extra = pvlib.irradiance.get_extra_radiation(doy_arr)

    out = pd.DataFrame(
        {
            "dni_erbs": np.clip(np.nan_to_num(erbs["dni"], nan=0.0), 0.0, 1200.0).astype("float32"),
            "dhi_erbs": np.clip(np.nan_to_num(erbs["dhi"], nan=0.0), 0.0, 800.0).astype("float32"),
            "dni_extra": np.asarray(dni_extra, dtype="float32"),
        },
        index=weather_astro_df.index,
    )
    return out


def compute_poa_for_orientation(
    ghi: np.ndarray,
    dni: np.ndarray,
    dhi: np.ndarray,
    dni_extra: np.ndarray,
    solar_zenith: np.ndarray,
    solar_azimuth: np.ndarray,
    tilt_deg: float,
    azimuth_deg: float,
    albedo: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """给定固定的组件倾角 ``tilt_deg`` 与方位角 ``azimuth_deg``，用 Hay-Davies 模型计算斜面总辐照 POA 及入射角余弦。

    Parameters
    ----------
    tilt_deg : float
        组件平面与水平面的倾角（°），0° 表示完全水平平铺。
    azimuth_deg : float
        组件朝向方位角（°），正南为 180°，东偏南 < 180°，西偏南 > 180°。
    albedo : float
        地面反射率（反照率），实测 ``ssr/ssrd ≈ 0.85`` 对应 ``albedo ≈ 0.15``。

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(poa_global, cos_aoi)``：斜面总辐照 (W/m²) 与截断至 ``[0, 1]`` 的入射角余弦。
    """
    irr = pvlib.irradiance.get_total_irradiance(
        surface_tilt=tilt_deg,
        surface_azimuth=azimuth_deg,
        solar_zenith=solar_zenith,
        solar_azimuth=solar_azimuth,
        dni=dni,
        ghi=ghi,
        dhi=dhi,
        dni_extra=dni_extra,
        albedo=albedo,
        model="haydavies",
    )
    poa = np.clip(np.nan_to_num(irr["poa_global"], nan=0.0), 0.0, 1400.0)
    aoi = pvlib.irradiance.aoi(
        surface_tilt=tilt_deg,
        surface_azimuth=azimuth_deg,
        solar_zenith=solar_zenith,
        solar_azimuth=solar_azimuth,
    )
    cos_aoi = np.clip(np.cos(np.deg2rad(np.nan_to_num(aoi, nan=90.0))), 0.0, 1.0)
    return poa, cos_aoi


def compute_faiman_cell_temp(
    irradiance_wm2: np.ndarray,
    t2m_c: np.ndarray,
    ws10m: np.ndarray,
    microclimate_bias_c: float = 2.08,
) -> np.ndarray:
    """基于标准 Faiman 物理传热模型估算光伏组件背板/电池片温度（保证不低于环境气温）。

    计算公式（pvlib 默认参数 ``U0=25.0, U1=6.84``）：
    .. math::
        T_{\\text{cell}} = (T_{2m} + \\Delta T_{\\text{micro}}) + \\frac{E_{\\text{irr}}}{U_0 + U_1 \\cdot v_{10m}}

    其中 ``microclimate_bias_c`` 为离线气象传感器与 EC 2m 预报的白天热岛微气候常值偏移（约 +2.08 °C）。
    """
    t_air = np.asarray(t2m_c, dtype="float64") + microclimate_bias_c
    ws = np.clip(np.asarray(ws10m, dtype="float64"), 0.0, 30.0)
    irr = np.clip(np.asarray(irradiance_wm2, dtype="float64"), 0.0, 1500.0)
    t_cell = pvlib.temperature.faiman(poa_global=irr, temp_air=t_air, wind_speed=ws)
    return np.asarray(t_cell, dtype="float64")


def fit_effective_orientations(
    train_df: pd.DataFrame,
    target_col: str = "power_norm",
    microclimate_bias_c: float = 2.08,
    min_clear_samples: int = 80,
) -> dict[str, dict[str, float]]:
    """严格在训练折内部为每台逆变器拟合等效倾角、方位角与比例系数 ``(tilt_deg, azimuth_deg, scale_k)``。

    由于运维无法提供组件倾角与方位角设计图纸，本函数仅利用训练折内的高晴空无干扰样本
    （``is_valid_train``、``elev >= 12°``、``ssrd_kt >= 150``、``tcc <= 0.25``、``kt_ec >= 0.55``），
    先做粗粒度全局网格搜索，再用 Nelder-Mead 连续局部寻优，最小化物理模型输出与 ``power_norm`` 的 MSE。
    若某台逆变器在训练折中晴空样本不足 ``min_clear_samples``，则退回先验 ``(tilt=10°, azimuth=180°, k=1.0)``。
    """
    need_erbs = not {"dni_erbs", "dhi_erbs", "dni_extra"}.issubset(train_df.columns)
    work = train_df.copy()
    if need_erbs:
        erbs_df = compute_erbs_decomposition(work)
        for c in erbs_df.columns:
            work[c] = erbs_df[c].values

    # 筛选高晴空、未限电、太阳高度足够高的训练样本
    clear_mask = (
        work["is_valid_train"]
        & (~work["is_night"])
        & (work["solar_elevation"] >= 12.0)
        & (work["ssrd_kt"] >= 150.0)
        & (work["tcc"] <= 0.25)
        & (work["kt_ec"] >= 0.55)
        & work[target_col].notna()
    )
    clear_df = work[clear_mask]

    # 粗搜网格：倾角 0~35°、方位角 120~240°（东偏南到西偏南）
    tilt_grid = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0]
    azim_grid = [120.0, 140.0, 160.0, 170.0, 180.0, 190.0, 200.0, 220.0, 240.0]

    fitted: dict[str, dict[str, float]] = {}
    for st in sorted(work["station_id"].unique()):
        sub = clear_df[clear_df["station_id"] == st]
        n_clr = len(sub)
        if n_clr < min_clear_samples:
            fitted[st] = {
                "tilt_deg": 10.0,
                "azimuth_deg": 180.0,
                "scale_k": 1.0,
                "n_clear": float(n_clr),
                "fit_rmse_norm": np.nan,
                "used_fallback": 1.0,
            }
            continue

        ghi = sub["ssrd_kt"].to_numpy(dtype="float64")
        dni = sub["dni_erbs"].to_numpy(dtype="float64")
        dhi = sub["dhi_erbs"].to_numpy(dtype="float64")
        dni_ex = sub["dni_extra"].to_numpy(dtype="float64")
        zen = sub["solar_zenith"].to_numpy(dtype="float64")
        az = sub["solar_azimuth"].to_numpy(dtype="float64")
        t2m = sub["t2m_c"].to_numpy(dtype="float64")
        ws = sub["ws10m"].to_numpy(dtype="float64")
        y = sub[target_col].to_numpy(dtype="float64")

        def eval_tilt_azim(tilt: float, azim: float) -> tuple[float, float]:
            """评估单组 (tilt, azim) 的物理拟合 MSE 与解析最优比例系数 scale_k。"""
            poa, _ = compute_poa_for_orientation(ghi, dni, dhi, dni_ex, zen, az, tilt, azim)
            tc = compute_faiman_cell_temp(poa, t2m, ws, microclimate_bias_c)
            # 晶硅组件标准功率温度系数 -0.4%/°C（STC 基准 25°C, 1000 W/m²）
            x = (poa / 1000.0) * (1.0 - 0.004 * (tc - 25.0))
            denom = float(np.dot(x, x))
            # 最小二乘闭式解求最优比例因子 k，并限制在物理合理区间 [0.70, 1.30]
            k = float(np.clip(np.dot(x, y) / max(denom, 1e-6), 0.70, 1.30))
            mse = float(np.mean((k * x - y) ** 2))
            return mse, k

        # 第一步：粗网格全局扫描，避免局部极小值
        best_mse = np.inf
        best_pair = (10.0, 180.0)
        for tg in tilt_grid:
            for ag in azim_grid:
                mse, _ = eval_tilt_azim(tg, ag)
                if mse < best_mse:
                    best_mse = mse
                    best_pair = (tg, ag)

        # 第二步：以粗搜最优点为初值做 Nelder-Mead 连续精调
        def obj(params: np.ndarray) -> float:
            t_v, a_v = float(params[0]), float(params[1])
            if not (0.0 <= t_v <= 45.0 and 90.0 <= a_v <= 270.0):
                return 1e6
            return eval_tilt_azim(t_v, a_v)[0]

        res = minimize(
            obj,
            x0=np.array(best_pair, dtype="float64"),
            method="Nelder-Mead",
            options={"maxiter": 80, "xatol": 0.5, "fatol": 1e-6},
        )
        t_opt = float(np.clip(res.x[0], 0.0, 45.0))
        a_opt = float(np.clip(res.x[1], 90.0, 270.0))
        final_mse, k_opt = eval_tilt_azim(t_opt, a_opt)
        fitted[st] = {
            "tilt_deg": round(t_opt, 2),
            "azimuth_deg": round(a_opt, 2),
            "scale_k": round(k_opt, 4),
            "n_clear": float(n_clr),
            "fit_rmse_norm": round(float(np.sqrt(final_mse)), 4),
            "used_fallback": 0.0,
        }
    return fitted


def add_poa_and_b2_columns(
    df: pd.DataFrame,
    orientations: dict[str, dict[str, float]],
    microclimate_bias_c: float = 2.08,
) -> pd.DataFrame:
    """根据拟合得到的等效朝向字典，为数据集附加斜面 POA 特征及物理基线 ``B2_24h`` 标准化预测值。

    新增列：``poa_est``、``cos_aoi_est``、``eff_poa_temp_adj``、``y_norm_b2_physics``。
    """
    out = df.copy()
    if not {"dni_erbs", "dhi_erbs", "dni_extra"}.issubset(out.columns):
        erbs_df = compute_erbs_decomposition(out)
        for c in erbs_df.columns:
            out[c] = erbs_df[c].values

    poa_arr = np.zeros(len(out), dtype="float32")
    cos_arr = np.zeros(len(out), dtype="float32")
    eff_poa_arr = np.zeros(len(out), dtype="float32")
    b2_norm_arr = np.zeros(len(out), dtype="float32")

    for st, idx in out.groupby("station_id").groups.items():
        pos = out.index.get_indexer(idx)
        ori = orientations.get(st, {"tilt_deg": 10.0, "azimuth_deg": 180.0, "scale_k": 1.0})
        sub = out.iloc[pos]
        poa, cos_aoi = compute_poa_for_orientation(
            ghi=sub["ssrd_kt"].to_numpy(dtype="float64"),
            dni=sub["dni_erbs"].to_numpy(dtype="float64"),
            dhi=sub["dhi_erbs"].to_numpy(dtype="float64"),
            dni_extra=sub["dni_extra"].to_numpy(dtype="float64"),
            solar_zenith=sub["solar_zenith"].to_numpy(dtype="float64"),
            solar_azimuth=sub["solar_azimuth"].to_numpy(dtype="float64"),
            tilt_deg=float(ori["tilt_deg"]),
            azimuth_deg=float(ori["azimuth_deg"]),
        )
        tc = compute_faiman_cell_temp(
            poa,
            sub["t2m_c"].to_numpy(dtype="float64"),
            sub["ws10m"].to_numpy(dtype="float64"),
            microclimate_bias_c=microclimate_bias_c,
        )
        eff_poa = poa * (1.0 - 0.004 * (tc - 25.0))
        poa_arr[pos] = poa.astype("float32")
        cos_arr[pos] = cos_aoi.astype("float32")
        eff_poa_arr[pos] = eff_poa.astype("float32")
        b2_norm_arr[pos] = (float(ori["scale_k"]) * eff_poa / 1000.0).astype("float32")

    out["poa_est"] = poa_arr
    out["cos_aoi_est"] = cos_arr
    out["eff_poa_temp_adj"] = eff_poa_arr
    out["y_norm_b2_physics"] = b2_norm_arr
    return out


def add_24h_static_and_context_features(
    df: pd.DataFrame,
    microclimate_bias_c: float = 2.08,
) -> pd.DataFrame:
    """为 24h 模型主面板构造 F1a 物理特征、F2 预报上下文特征及 F3 静态/季节特征。

    无泄漏说明：
    - F2 中的前后滑窗与爬坡特征仅对气象预报序列（``ssrd_kt, kt_ec, tcc``）计算，**绝不触碰目标功率**。
    - 线上 15 分钟滚动推理时，商业 EC HRES 一次性给出未来 24~72 小时完整预报序列，
      因此对目标时刻 ``t`` 使用对称窗（±1h / ±2h / ±3h）在线上完全因果可得，可有效补偿气象预报相位抖动。
    """
    out = df.copy()

    # F1a：基于水平面总辐照估算 Faiman 电池片温度，并计算温度折减等效辐照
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

    # F2：先在去重排序后的全厂统一时间戳轴上计算一次气象上下文，再映射回 7 台逆变器面板（高效且避免错行）
    w_ts = (
        out[["timestamp", "ssrd_kt", "kt_ec", "tcc"]]
        .drop_duplicates("timestamp")
        .sort_values("timestamp")
        .set_index("timestamp")
    )
    ctx = pd.DataFrame(index=w_ts.index)
    # 1h/2h 前后滞后与超前辐照（边界用边缘值填充，避免首尾 NaN）
    ctx["ssrd_kt_lag4"] = w_ts["ssrd_kt"].shift(4).bfill().astype("float32")
    ctx["ssrd_kt_lead4"] = w_ts["ssrd_kt"].shift(-4).ffill().astype("float32")
    ctx["ssrd_kt_lag8"] = w_ts["ssrd_kt"].shift(8).bfill().astype("float32")
    ctx["ssrd_kt_lead8"] = w_ts["ssrd_kt"].shift(-8).ffill().astype("float32")
    # 跨度 2 小时的预报辐照爬坡速率（上升为正，下降为负）
    ctx["ssrd_kt_ramp_2h"] = (ctx["ssrd_kt_lead4"] - ctx["ssrd_kt_lag4"]).astype("float32")
    # ±1 小时（9 步）对称滑窗：刻画局部晴空均值与碎云波动剧烈度
    ctx["kt_ec_roll_mean_9"] = w_ts["kt_ec"].rolling(9, center=True, min_periods=1).mean().astype("float32")
    ctx["kt_ec_roll_std_9"] = w_ts["kt_ec"].rolling(9, center=True, min_periods=1).std().fillna(0.0).astype("float32")
    # ±3 小时（25 步）对称滑窗：刻画半日尺度宏观天气型（全晴/阴雨/转晴）
    ctx["kt_ec_roll_mean_25"] = w_ts["kt_ec"].rolling(25, center=True, min_periods=1).mean().astype("float32")
    ctx["tcc_roll_mean_25"] = w_ts["tcc"].rolling(25, center=True, min_periods=1).mean().astype("float32")

    for col in ctx.columns:
        out[col] = out["timestamp"].map(ctx[col])

    # F3：年积日与午后指示位（用于捕捉太阳轨迹季节变化及东西向遮挡不对称性）
    ts_ser = pd.to_datetime(out["timestamp"])
    out["day_of_year"] = ts_ser.dt.day_of_year.astype("int16")
    out["is_afternoon"] = (out["solar_azimuth"] >= 180.0).astype("int8")

    # 显式将类别列转为 category，确保 LightGBM / CatBoost 启用原生类别特征分裂
    for col in CATEGORICAL_COLS:
        if col in out.columns:
            out[col] = out[col].astype("category")

    return out


def get_feature_list(
    stages: list[str],
    include_station_id: bool = True,
) -> list[str]:
    """按阶段标签组合（如 ``['F0', 'F1a', 'F2', 'F3']``）组装有序、去重的特征列名列表。"""
    stage_map = {
        "F0": F0_BASE_COLS,
        "F1a": F1A_PHYSICS_COLS,
        "F1b": F1B_POA_COLS,
        "F2": F2_CONTEXT_COLS,
        "F3": F3_STATIC_INTERACTION_COLS,
    }
    cols: list[str] = []
    for st in stages:
        if st not in stage_map:
            raise ValueError(f"未知的特征阶段标签 {st!r}，可选值为 {list(stage_map)}")
        cols.extend(stage_map[st])
    if include_station_id and "station_id" not in cols:
        cols.append("station_id")
    # 保序去重
    return list(dict.fromkeys(cols))
