"""24h 光伏预测特征工程注册表（F0 / F1 / F2 / F3 与锁定 23 维 Clean23）。

本模块严格遵守商业版 EC HRES 字段白名单与精简原则：
1. 云量仅使用总云量 ``tcc``（不使用 ``lcc / mcc / hcc``），严禁依赖商业接口不提供的 ``direct / diffuse``。
2. 不做缺乏图纸依据的等效倾角/方位角反演及斜面 POA 猜测估算；仅在水平面总辐照 ``ssrd_kt`` 上构造
   Faiman 温升代理交互特征（由树模型自适应学习各站点与季节的真实效率曲线）。
3. 经过阶段 05 消融与剪枝验证，最终锁定的 23 维生产特征集为 :data:`CLEAN23_COLS`
   （线上商业 EC HRES 仅需 4 个核心气象字段：``ssrd, tcc, t2m, ws10m``）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pvlib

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

# F1：水平面光伏物理派生特征 + 辅助气象要素（6 维）
F1_PHYSICS_COLS = [
    "kt_ec",             # 预报晴空指数 = ssrd_kt / cs_ghi，衡量云层透光率 [0, 1.25]
    "t_cell_faiman",     # Faiman 模型估算的组件电池温度代理特征 (°C)
    "eff_ghi_temp_adj",  # 温度折减等效水平面辐照交互特征 = ssrd_kt * [1 - 0.004 * (T_cell - 25)]
    "rh",                # 相对湿度 [0, 1]（阶段 05 剪枝中被剔除）
    "sp_kpa",            # 地面气压 (kPa)（阶段 05 剪枝中被剔除）
    "tp_lin",            # 降水量 (mm/h)（阶段 05 剪枝中被剔除）
]
F1A_PHYSICS_COLS = F1_PHYSICS_COLS  # 向下兼容旧 Notebook 引用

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
    "day_of_year",       # 年积日（1~366），用于捕捉冬季低角遮挡导致的季节性效率变化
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


def compute_faiman_cell_temp(
    irradiance_wm2: np.ndarray,
    t2m_c: np.ndarray,
    ws10m: np.ndarray,
    microclimate_bias_c: float = 2.06,
) -> np.ndarray:
    """基于 pvlib Faiman 传热公式构造组件温度代理特征（保证不低于环境气温）。

    说明：在无组件背板实测温度与散热系数标定时，本输出仅作为供树模型学习的单调非线性物理交互特征，
    不直接作为刚性物理预测公式。``microclimate_bias_c`` 为离线场站温度传感器在非 Holdout 期
    （``<= 2026-10-25``）标定的白天微气候热岛偏置 (+2.06 °C)。
    """
    t_air = np.asarray(t2m_c, dtype="float64") + microclimate_bias_c
    ws = np.clip(np.asarray(ws10m, dtype="float64"), 0.0, 30.0)
    irr = np.clip(np.asarray(irradiance_wm2, dtype="float64"), 0.0, 1500.0)
    t_cell = pvlib.temperature.faiman(poa_global=irr, temp_air=t_air, wind_speed=ws)
    return np.asarray(t_cell, dtype="float64")


def add_24h_static_and_context_features(
    df: pd.DataFrame,
    microclimate_bias_c: float = 2.06,
    require_context_buffer: bool = False,
) -> pd.DataFrame:
    """为 24h 模型主面板构造 F1 水平面物理特征、F2 预报上下文特征及 F3 静态/季节特征。

    无泄漏与网格安全说明：
    - F2 中的前后滑窗与爬坡特征仅对气象预报序列（``ssrd_kt, kt_ec, tcc``）计算，**绝不触碰目标功率**。
    - 强制先将气象时间戳对齐到严格等步长 ``15min`` 连续时间轴再做 ``shift / rolling``，
      彻底防范缺行导致按行偏移错位（如跳跨数小时或跨天）；边缘填充严格限定于首尾边界，不跨内部缺口外推。
    - 当 ``require_context_buffer=True``（线上推理前置自检模式）时，强制校验输入气象跨度至少覆盖
      ``>= 25`` 个 15 分钟格（6 小时）且无内部时间断档，否则抛出 ``ValueError``。
    """
    out = df.copy()

    # F1：基于水平面总辐照构造 Faiman 电池温度代理特征及温度折减交互特征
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

    # F2：先在去重排序后的严格等步长 15min 连续时间轴上计算一次气象上下文，再映射回各逆变器面板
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
                    f"线上 F2 上下文特征需要至少 25 步（6 小时）气象缓冲，当前仅 {len(full_15m_grid)} 步"
                )
            if len(w_ts) != len(full_15m_grid):
                raise ValueError(
                    f"输入气象时间戳存在 {len(full_15m_grid) - len(w_ts)} 个 15min 断档，不满足连续缓冲校验"
                )
        w_grid = w_ts.reindex(full_15m_grid)
    else:
        if require_context_buffer:
            raise ValueError("线上 F2 上下文特征需要至少 25 步（6 小时）气象缓冲，当前不足 2 步")
        w_grid = w_ts

    def _edge_shift(series: pd.Series, periods: int) -> pd.Series:
        """在规则 15min 网格上平移，并仅对首/尾边界 ``|periods|`` 格用边缘值补齐，绝不跨内部缺口错位填充。"""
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
    # 1h/2h 前后滞后与超前辐照（严格按 15min 时间步平移，仅对首尾边界补齐）
    ctx["ssrd_kt_lag4"] = _edge_shift(w_grid["ssrd_kt"], 4)
    ctx["ssrd_kt_lead4"] = _edge_shift(w_grid["ssrd_kt"], -4)
    ctx["ssrd_kt_lag8"] = _edge_shift(w_grid["ssrd_kt"], 8)
    ctx["ssrd_kt_lead8"] = _edge_shift(w_grid["ssrd_kt"], -8)
    # 跨度 2 小时的预报辐照爬坡速率（上升为正，下降为负）
    ctx["ssrd_kt_ramp_2h"] = (ctx["ssrd_kt_lead4"] - ctx["ssrd_kt_lag4"]).astype("float32")
    # ±1 小时（9 步）对称滑窗：刻画局部晴空均值与碎云波动剧烈度
    ctx["kt_ec_roll_mean_9"] = w_grid["kt_ec"].rolling(9, center=True, min_periods=1).mean().astype("float32")
    ctx["kt_ec_roll_std_9"] = w_grid["kt_ec"].rolling(9, center=True, min_periods=1).std().fillna(0.0).astype("float32")
    # ±3 小时（25 步）对称滑窗：刻画半日尺度宏观天气型（全晴/阴雨/转晴）
    ctx["kt_ec_roll_mean_25"] = w_grid["kt_ec"].rolling(25, center=True, min_periods=1).mean().astype("float32")
    ctx["tcc_roll_mean_25"] = w_grid["tcc"].rolling(25, center=True, min_periods=1).mean().astype("float32")

    ts_ser = pd.to_datetime(out["timestamp"])
    for col in ctx.columns:
        out[col] = ts_ser.map(ctx[col])

    # F3：年积日与午后指示位（用于捕捉太阳轨迹季节变化及东西向遮挡不对称性）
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
    """按阶段标签组合（如 ``['F0', 'F1', 'F2', 'F3']``）组装有序、去重的特征列名列表。"""
    stage_map = {
        "F0": F0_BASE_COLS,
        "F1": F1_PHYSICS_COLS,
        "F1a": F1_PHYSICS_COLS,  # 向下兼容旧命名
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
