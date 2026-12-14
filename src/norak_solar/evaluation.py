"""统一评测指标、交叉验证划分、四步物理后处理、统计显著性检验与三大固定基线实现模块。

核心口径约定：
1. **双口径准确率**：始终同时输出全天准确率（含夜间）与白天准确率（``solar_elevation > 0°``），
   公式统一为 :math:`\\text{Accuracy} = (1 - \\text{RMSE} / P_{\\text{denom}}) \\times 100\\%`。
2. **可配置分母**：通过 ``denominator_mode`` 切换 ``rated_kw``（铭牌容量，默认）、``effective_kw``（有效装机）
   或 ``online_kw``（限电有效上限），所有阶段代码共享本模块口径。
3. **三层汇报**：单台逆变器明细 -> 7 台等权/装机加权均值 -> 540 kW 全厂汇总（仅对 7 台同时有效的时间戳求和）。
4. **严格因果**：4 小时滚动评测强制 ``t_obs = issue_time - 15min`` 且容量映射采用 ``issue_date - 1``，杜绝跨午夜偷看。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FoldSpec:
    """单个时间扩展窗口（Expanding Window）验证折的日期边界定义。"""

    name: str
    train_end: pd.Timestamp   # 训练集截止日（含）
    val_start: pd.Timestamp   # 验证集起始日（含）
    val_end: pd.Timestamp     # 验证集结束日（含）


def get_cv_folds(cfg: dict[str, Any]) -> list[FoldSpec]:
    """从 ``config.yaml`` 读取主评测 6 折跨季节时间扩展验证方案（2025-10 ~ 2026-10）。"""
    return [
        FoldSpec(
            name=f["name"],
            train_end=pd.Timestamp(f["train_end"]),
            val_start=pd.Timestamp(f["val_start"]),
            val_end=pd.Timestamp(f["val_end"]),
        )
        for f in cfg["evaluation"]["cv_folds"]
    ]


def get_holdout_split(cfg: dict[str, Any]) -> FoldSpec:
    """从 ``config.yaml`` 读取最终封存的 36 天独立测试集 Holdout（2026-10-26 ~ 2026-11-30）。"""
    h = cfg["evaluation"]["holdout"]
    return FoldSpec(
        name=h["name"],
        train_end=pd.Timestamp(h["train_end"]),
        val_start=pd.Timestamp(h["val_start"]),
        val_end=pd.Timestamp(h["val_end"]),
    )


def get_monthly_blocked_folds(
    dates: pd.Series | pd.DatetimeIndex,
    embargo_days: int = 3,
    min_val_days: int = 15,
) -> list[dict[str, Any]]:
    """生成 24h 模型辅助稳态评估用的“按月留一阻塞交叉验证（Monthly Blocked CV）”划分。

    每次留出一个完整自然月作为验证集，并在该验证月前后各设置 ``±embargo_days`` 天隔离带，
    不参与训练，以消除相邻数日天气型自相关对特征筛选稳态评估的干扰。
    """
    d_ser = pd.Series(pd.to_datetime(dates).unique()).sort_values()
    months = sorted(d_ser.dt.to_period("M").unique())
    folds = []
    for m in months:
        m_dates = d_ser[d_ser.dt.to_period("M") == m]
        if len(m_dates) < min_val_days:
            continue
        v_start = m_dates.min()
        v_end = m_dates.max()
        emb_start = v_start - pd.Timedelta(days=embargo_days)
        emb_end = v_end + pd.Timedelta(days=embargo_days)
        folds.append(
            {
                "name": f"Block_{m}",
                "val_start": v_start,
                "val_end": v_end,
                "embargo_start": emb_start,
                "embargo_end": emb_end,
            }
        )
    return folds


def postprocess_power(
    y_norm_pred: np.ndarray | pd.Series,
    c_eff_kw: np.ndarray | pd.Series,
    p_clip_kw: np.ndarray | pd.Series,
    rated_kw: np.ndarray | pd.Series,
    solar_elevation: np.ndarray | pd.Series,
    daytime_elevation_deg: float = 0.0,
    upper_ratio: float = 1.15,
) -> np.ndarray:
    """四步物理后处理还原：将无量纲标准化预测值 ``y_norm_pred`` 还原为物理功率 ``pred_kw``。

    四步依次为：
    1. 非负截断：:math:`\\hat{y}_{\\text{norm}} \\leftarrow \\max(\\hat{y}_{\\text{norm}}, 0)`；
    2. 硬件装机还原并叠加限电削顶：:math:`\\hat{P} = \\min(C_{\\text{eff}} \\cdot \\hat{y}_{\\text{norm}},\\; P_{\\text{clip}})`；
    3. 铭牌安全硬上限：截断于 :math:`[0,\\; 1.15 \\times P_{\\text{rated}}]`（兼容短时云边缘增强）；
    4. 夜间强制归零：当 ``solar_elevation <= daytime_elevation_deg`` 时严格输出 ``0.0``。
    """
    yn = np.maximum(np.asarray(y_norm_pred, dtype="float64"), 0.0)
    ce = np.asarray(c_eff_kw, dtype="float64")
    pc = np.asarray(p_clip_kw, dtype="float64")
    rk = np.asarray(rated_kw, dtype="float64")
    el = np.asarray(solar_elevation, dtype="float64")

    p_kw = np.minimum(ce * yn, pc)
    p_kw = np.clip(p_kw, 0.0, rk * upper_ratio)
    p_kw = np.where(el <= daytime_elevation_deg, 0.0, p_kw)
    return p_kw


def resolve_denominator(
    df: pd.DataFrame,
    denominator_mode: str = "rated_kw",
) -> float:
    """根据配置的 ``denominator_mode`` 解析单台逆变器准确率公式的分母容量 (kW)。

    - ``rated_kw``：铭牌额定装机容量（默认，与行业常规考核对齐）；
    - ``effective_kw``：Channel A 因果有效硬件装机均值 ``mean(c_eff_channel_a_kw)``（反映真实在运装机）；
    - ``online_kw``：考虑限电削顶后的在线可用上限均值 ``mean(min(c_eff, p_clip))``。
    """
    if denominator_mode == "rated_kw":
        return float(df["rated_kw"].iloc[0])
    if denominator_mode == "effective_kw":
        return float(df["c_eff_channel_a_kw"].mean())
    if denominator_mode == "online_kw":
        return float(np.minimum(df["c_eff_channel_a_kw"], df["p_clip_channel_a_kw"]).mean())
    raise ValueError(f"未知的准确率分母模式 denominator_mode: {denominator_mode!r}")


def compute_station_metrics(
    df: pd.DataFrame,
    pred_col: str = "pred_kw",
    target_col: str = "active_power_kw",
    denominator_mode: str = "rated_kw",
    daytime_elevation_deg: float = 0.0,
) -> dict[str, float]:
    """计算单台逆变器（或全厂汇总序列）的双口径准确率及全套诊断指标。

    返回指标包括：
    - ``acc_full_pct`` / ``acc_day_pct``：按配置分母计算的全天与白天准确率 (%)；
    - ``acc_day_eff_pct``：始终以有效装机 ``C_eff`` 为分母的白天准确率（用于剥离缺串导致的铭牌虚高）；
    - ``rmse_full_kw`` / ``rmse_day_kw`` / ``mae_full_kw`` / ``mae_day_kw`` / ``bias_day_kw``；
    - ``daily_energy_mape_pct``：日电量平均绝对百分比误差（剔除日发电量低于中位数 10% 的极阴雨日）；
    - ``ramp_mae_kw``：相邻 15 分钟功率爬坡变化量 MAE；
    - ``night_zero_pct``：夜间预测精确归零率（必须为 100.0%）。
    """
    sub = df.dropna(subset=[pred_col, target_col]).copy()
    if len(sub) == 0:
        return {"n_full": 0, "n_day": 0}

    y_true = sub[target_col].to_numpy(dtype="float64")
    y_pred = sub[pred_col].to_numpy(dtype="float64")
    err = y_pred - y_true

    is_day = sub["solar_elevation"].to_numpy(dtype="float64") > daytime_elevation_deg
    is_night = ~is_day

    denom = resolve_denominator(sub, denominator_mode)
    c_eff_mean = float(sub["c_eff_channel_a_kw"].mean()) if "c_eff_channel_a_kw" in sub else denom

    rmse_full = float(np.sqrt(np.mean(err**2)))
    mae_full = float(np.mean(np.abs(err)))
    acc_full = (1.0 - rmse_full / denom) * 100.0

    if is_day.any():
        err_day = err[is_day]
        rmse_day = float(np.sqrt(np.mean(err_day**2)))
        mae_day = float(np.mean(np.abs(err_day)))
        bias_day = float(np.mean(err_day))
        acc_day = (1.0 - rmse_day / denom) * 100.0
        acc_day_eff = (1.0 - rmse_day / max(c_eff_mean, 1e-6)) * 100.0
    else:
        rmse_day = mae_day = bias_day = acc_day = acc_day_eff = np.nan

    night_zero_rate = float(np.mean(y_pred[is_night] == 0.0) * 100.0) if is_night.any() else 100.0

    # 日电量 MAPE：过滤极低发电量的暴雨/停机日（低于中位数 10%），防止分母趋近于 0 失真；
    # 多步滚动表按 (date, horizon_h) 分组，避免同一目标日被多起报步长重复叠加
    if "date" in sub.columns:
        grp_e = ["date", "horizon_h"] if "horizon_h" in sub.columns else ["date"]
        d_agg = sub.groupby(grp_e).agg(y_sum=(target_col, "sum"), p_sum=(pred_col, "sum"))
        thr = 0.10 * float(d_agg["y_sum"].median()) if len(d_agg) > 0 else 0.0
        d_ok = d_agg[d_agg["y_sum"] >= max(thr, 1.0)]
        daily_energy_mape = (
            float(((d_ok["p_sum"] - d_ok["y_sum"]).abs() / d_ok["y_sum"]).mean() * 100.0)
            if len(d_ok) > 0
            else np.nan
        )
    else:
        daily_energy_mape = np.nan

    # 相邻 15 分钟爬坡误差 MAE：多起报滚动表必须在同一 issue_time 预测轨迹内计算相邻 15 分钟差分
    if "timestamp" in sub.columns and len(sub) > 1:
        if "issue_time" in sub.columns:
            sub_s = sub.sort_values(["issue_time", "timestamp"])
            same_origin = sub_s["issue_time"].eq(sub_s["issue_time"].shift(1))
            dt_ok = same_origin & (sub_s["timestamp"].diff() == pd.Timedelta(minutes=15))
        else:
            sub_s = sub.sort_values("timestamp")
            dt_ok = sub_s["timestamp"].diff() == pd.Timedelta(minutes=15)
        dy_t = sub_s[target_col].diff()[dt_ok]
        dy_p = sub_s[pred_col].diff()[dt_ok]
        ramp_mae = float(np.mean(np.abs(dy_p - dy_t))) if len(dy_t) > 0 else np.nan
    else:
        ramp_mae = np.nan

    return {
        "n_full": float(len(sub)),
        "n_day": float(is_day.sum()),
        "denom_kw": denom,
        "acc_full_pct": acc_full,
        "acc_day_pct": acc_day,
        "acc_day_eff_pct": acc_day_eff,
        "rmse_full_kw": rmse_full,
        "rmse_day_kw": rmse_day,
        "mae_full_kw": mae_full,
        "mae_day_kw": mae_day,
        "bias_day_kw": bias_day,
        "daily_energy_mape_pct": daily_energy_mape,
        "ramp_mae_kw": ramp_mae,
        "night_zero_pct": night_zero_rate,
    }


def evaluate_predictions(
    df: pd.DataFrame,
    pred_col: str = "pred_kw",
    target_col: str = "active_power_kw",
    denominator_mode: str = "rated_kw",
    daytime_elevation_deg: float = 0.0,
    n_expected_site_stations: int = 7,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """生成三层评测报告：单台逆变器明细表 + 7 台等权/加权汇总 + 540 kW 全厂并网汇总。

    注：全厂汇总仅在所有 ``n_expected_site_stations``（默认 7 台）逆变器同时有效的时间戳上求和，
    避免某台逆变器单点缺失导致全厂功率人为偏低。
    """
    rows = []
    for st, grp in df.groupby("station_id", sort=True):
        m = compute_station_metrics(
            grp,
            pred_col=pred_col,
            target_col=target_col,
            denominator_mode=denominator_mode,
            daytime_elevation_deg=daytime_elevation_deg,
        )
        rows.append({"station_id": st, "rated_kw": float(grp["rated_kw"].iloc[0]), **m})
    per_station = pd.DataFrame(rows)

    # 装机容量权重（用于计算装机加权准确率）
    w_rated = per_station["rated_kw"] / per_station["rated_kw"].sum()
    summary: dict[str, float] = {
        "equal_acc_full_pct": float(per_station["acc_full_pct"].mean()),
        "equal_acc_day_pct": float(per_station["acc_day_pct"].mean()),
        "equal_acc_day_eff_pct": float(per_station["acc_day_eff_pct"].mean()),
        "weighted_acc_full_pct": float((per_station["acc_full_pct"] * w_rated).sum()),
        "weighted_acc_day_pct": float((per_station["acc_day_pct"] * w_rated).sum()),
        "mean_mae_day_kw": float(per_station["mae_day_kw"].mean()),
        "min_night_zero_pct": float(per_station["night_zero_pct"].min()),
    }

    # 全厂并网汇总层（仅保留 n_expected_site_stations 台逆变器同时有效的共同键）
    # 关键修复（P0-2）：对含 issue_time / horizon_h 的多步滚动评测表，必须按 (issue_time, timestamp) 或
    # (horizon_h, timestamp) 分组求和，严禁跨不同起报时刻合并同一目标 timestamp 导致装机翻 K 倍与 RMSE 集合虚高！
    valid_df = df.dropna(subset=[pred_col, target_col])
    if "issue_time" in valid_df.columns:
        site_grp_cols = ["issue_time", "timestamp"]
    elif "horizon_h" in valid_df.columns:
        site_grp_cols = ["horizon_h", "timestamp"]
    else:
        site_grp_cols = ["timestamp"]

    key_counts = valid_df.groupby(site_grp_cols)["station_id"].nunique()
    common_keys = key_counts[key_counts == n_expected_site_stations].index
    if len(common_keys) > 0:
        if len(site_grp_cols) == 1:
            site_src = valid_df[valid_df["timestamp"].isin(common_keys)]
        else:
            common_key_df = common_keys.to_frame(index=False)
            site_src = valid_df.merge(common_key_df, on=site_grp_cols, how="inner")

        agg_spec: dict[str, tuple[str, str]] = {
            "active_power_kw": (target_col, "sum"),
            "pred_kw": (pred_col, "sum"),
            "rated_kw": ("rated_kw", "sum"),
            "c_eff_channel_a_kw": ("c_eff_channel_a_kw", "sum"),
            "p_clip_channel_a_kw": ("p_clip_channel_a_kw", "sum"),
            "solar_elevation": ("solar_elevation", "first"),
            "date": ("date", "first"),
        }
        if "horizon_h" in site_src.columns and "horizon_h" not in site_grp_cols:
            agg_spec["horizon_h"] = ("horizon_h", "first")

        site_df = site_src.groupby(site_grp_cols, as_index=False).agg(**agg_spec)
        site_m = compute_station_metrics(
            site_df,
            pred_col="pred_kw",
            target_col="active_power_kw",
            denominator_mode=denominator_mode,
            daytime_elevation_deg=daytime_elevation_deg,
        )
        summary["site_n_common_ts"] = float(len(common_keys))
        summary["site_acc_full_pct"] = float(site_m["acc_full_pct"])
        summary["site_acc_day_pct"] = float(site_m["acc_day_pct"])
    else:
        summary["site_n_common_ts"] = 0.0
        summary["site_acc_full_pct"] = np.nan
        summary["site_acc_day_pct"] = np.nan

    return per_station, summary


def paired_daily_bootstrap(
    df: pd.DataFrame,
    pred_a_col: str,
    pred_b_col: str,
    target_col: str = "active_power_kw",
    denominator_mode: str = "rated_kw",
    daytime_only: bool = True,
    daytime_elevation_deg: float = 0.0,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """按完整日历日（Day-level Block）做配对 Bootstrap 统计显著性检验（模型 B 相对模型 A 的准确率增量）。

    为什么要以“天”而非“15 分钟点”为单位抽样？
    因为同一天内的 96 个 15 分钟误差高度时间自相关，按点抽样会严重低估方差、制造假阳性；
    按完整天有放回重采样 ``n_boot`` 次，才能给出稳健的 95% 置信区间 ``[ci95_low_pp, ci95_high_pp]``。
    当 ``ci95_low_pp > 0`` 时，判定模型 B 统计显著优于模型 A。
    """
    sub = df.dropna(subset=[pred_a_col, pred_b_col, target_col]).copy()
    if daytime_only:
        sub = sub[sub["solar_elevation"] > daytime_elevation_deg]

    sub["se_a"] = (sub[pred_a_col] - sub[target_col]) ** 2
    sub["se_b"] = (sub[pred_b_col] - sub[target_col]) ** 2

    # 预先按 (date, station_id) 聚合平方误差和、样本数与分母和，使 1000 次日级重采样可全矩阵向量化计算
    # 当 denominator_mode 为 effective_kw / online_kw 时同步重采样分母均值，避免固定静态分母低估方差
    if denominator_mode == "rated_kw":
        sub["_denom_row"] = sub["rated_kw"].to_numpy(dtype="float64")
    elif denominator_mode == "effective_kw":
        sub["_denom_row"] = sub["c_eff_channel_a_kw"].to_numpy(dtype="float64")
    elif denominator_mode == "online_kw":
        sub["_denom_row"] = np.minimum(
            sub["c_eff_channel_a_kw"].to_numpy(dtype="float64"),
            sub["p_clip_channel_a_kw"].to_numpy(dtype="float64"),
        )
    else:
        raise ValueError(f"未知的准确率分母模式 denominator_mode: {denominator_mode!r}")

    daily_st = (
        sub.groupby(["date", "station_id"], as_index=False)
        .agg(
            se_a=("se_a", "sum"),
            se_b=("se_b", "sum"),
            n=("se_a", "size"),
            denom_sum=("_denom_row", "sum"),
        )
    )
    dates = np.array(sorted(daily_st["date"].unique()))
    stations = sorted(daily_st["station_id"].unique())
    date_to_i = {d: idx for idx, d in enumerate(dates)}
    st_to_j = {s: idx for idx, s in enumerate(stations)}

    D, S = len(dates), len(stations)
    se_a_mat = np.zeros((D, S), dtype="float64")
    se_b_mat = np.zeros((D, S), dtype="float64")
    n_mat = np.zeros((D, S), dtype="float64")
    denom_sum_mat = np.zeros((D, S), dtype="float64")

    for row in daily_st.itertuples(index=False):
        i = date_to_i[row.date]
        j = st_to_j[row.station_id]
        se_a_mat[i, j] = row.se_a
        se_b_mat[i, j] = row.se_b
        n_mat[i, j] = row.n
        denom_sum_mat[i, j] = row.denom_sum

    def mean_acc(se_sum: np.ndarray, n_sum: np.ndarray, d_sum: np.ndarray) -> float:
        ok = n_sum > 0
        rmse = np.sqrt(se_sum[ok] / n_sum[ok])
        denom = np.maximum(d_sum[ok] / n_sum[ok], 1e-6)
        return float(np.mean((1.0 - rmse / denom) * 100.0))

    n_tot = n_mat.sum(axis=0)
    d_tot = denom_sum_mat.sum(axis=0)
    obs_delta = mean_acc(se_b_mat.sum(axis=0), n_tot, d_tot) - mean_acc(
        se_a_mat.sum(axis=0), n_tot, d_tot
    )

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype="float64")
    for b in range(n_boot):
        idx = rng.integers(0, D, size=D)
        n_sum = n_mat[idx].sum(axis=0)
        d_sum = denom_sum_mat[idx].sum(axis=0)
        deltas[b] = mean_acc(se_b_mat[idx].sum(axis=0), n_sum, d_sum) - mean_acc(
            se_a_mat[idx].sum(axis=0), n_sum, d_sum
        )

    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
    return {
        "n_days": float(D),
        "delta_acc_pp": float(obs_delta),
        "ci95_low_pp": float(ci_low),
        "ci95_high_pp": float(ci_high),
        "p_value_one_sided": float(np.mean(deltas <= 0.0)),
        "is_significant": bool(ci_low > 0.0),
    }


def evaluate_rolling_4h_buckets(
    rolling_df: pd.DataFrame,
    pred_col: str,
    buckets: dict[str, list[int]],
    target_col: str = "active_power_kw",
    denominator_mode: str = "rated_kw",
    daytime_elevation_deg: float = 0.0,
    n_expected_site_stations: int = 7,
) -> pd.DataFrame:
    """按配置的预见期分桶（如 15min / 30min / 1h / 2h / 4h / all_4h）评测 4h 滚动 16 步预测精度。"""
    rows = []
    for bname, (h_lo, h_hi) in buckets.items():
        sub = rolling_df[(rolling_df["horizon_h"] >= h_lo) & (rolling_df["horizon_h"] <= h_hi)]
        if len(sub) == 0:
            continue
        _, summ = evaluate_predictions(
            sub,
            pred_col=pred_col,
            target_col=target_col,
            denominator_mode=denominator_mode,
            daytime_elevation_deg=daytime_elevation_deg,
            n_expected_site_stations=n_expected_site_stations,
        )
        rows.append({"bucket": bname, "h_min": h_lo, "h_max": h_hi, **summ})
    return pd.DataFrame(rows)


def predict_b1_24h_physics(
    df: pd.DataFrame,
    ssrd_col: str = "ssrd_kt",
    daytime_elevation_deg: float = 0.0,
    upper_ratio: float = 1.15,
) -> np.ndarray:
    """基线 ``B1_24h``：零训练参数的水平面物理模型（:math:`\\hat{y}_{\\text{norm}} = \\text{ssrd}_{kt} / 1000`）。

    含义：假设组件按水平面接收太阳总辐照、无温度折减、光电线性转换基准为 STC ``1000 W/m²``，
    再叠加 Channel A 因果硬件装机 ``C_eff`` 与限电削顶 ``P_clip`` 及夜间归零。
    该基线是衡量所有机器学习模型相对纯物理预报真实增量的核心标尺。
    """
    y_norm = df[ssrd_col].to_numpy(dtype="float64") / 1000.0
    return postprocess_power(
        y_norm_pred=y_norm,
        c_eff_kw=df["c_eff_channel_a_kw"],
        p_clip_kw=df["p_clip_channel_a_kw"],
        rated_kw=df["rated_kw"],
        solar_elevation=df["solar_elevation"],
        daytime_elevation_deg=daytime_elevation_deg,
        upper_ratio=upper_ratio,
    )


def predict_b0_24h_persistence(
    df: pd.DataFrame,
    daytime_elevation_deg: float = 0.0,
    upper_ratio: float = 1.15,
) -> np.ndarray:
    """基线 ``B0_24h``：无气象预报的昨日同时刻晴空持续法（Smart Persistence）。

    流程：
    1. 计算历史有效点观测晴空出力比 :math:`k_{t,\\text{obs}}(t) = \\text{clip}(y_{\\text{norm}}(t) / (\\text{cs\\_ghi}(t)/1000),\\; 0, 1.3)`；
    2. 严格按 ``(station_id, 日内时刻 HH:MM)`` 向后平移 1 天（昨日同时刻），将 :math:`k_{t,\\text{obs}}(t-24\\text{h})` 外推到今日理论晴空辐照；
    3. 若昨日同时刻缺测，则在同一日内时刻序列上最多向前沿用 3 天（``limit=3``），杜绝跨昼夜错位填充，仍缺失则回退至华东晴空均值 ``0.65``；
    4. 经四步物理后处理还原为功率。
    """
    tmp = df[["station_id", "timestamp", "power_norm", "cs_ghi", "is_valid_eval_net"]].copy()
    valid_net = tmp["is_valid_eval_net"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    tmp["kt_obs"] = np.where(
        valid_net & (tmp["cs_ghi"] >= 30.0),
        (tmp["power_norm"] / (tmp["cs_ghi"] / 1000.0)).clip(0.0, 1.3),
        np.nan,
    )
    ts_dt = pd.to_datetime(tmp["timestamp"])
    tmp["_tod_min"] = ts_dt.dt.hour * 60 + ts_dt.dt.minute
    tmp = tmp.sort_values(["station_id", "timestamp"])
    # 按 (逆变器, 日内同时刻) 向后平移 1 天并最多向前沿用 3 天同时刻，严禁跨时刻把前日傍晚填进次日清晨
    kt_prev = tmp.groupby(["station_id", "_tod_min"], sort=False)["kt_obs"].shift(1)
    kt_prev = kt_prev.groupby([tmp["station_id"], tmp["_tod_min"]], sort=False).ffill(limit=3).fillna(0.65)
    tmp["y_norm_b0"] = kt_prev * (tmp["cs_ghi"] / 1000.0)
    y_norm_aligned = tmp["y_norm_b0"].reindex(df.index).to_numpy(dtype="float64")
    return postprocess_power(
        y_norm_pred=y_norm_aligned,
        c_eff_kw=df["c_eff_channel_a_kw"],
        p_clip_kw=df["p_clip_channel_a_kw"],
        rated_kw=df["rated_kw"],
        solar_elevation=df["solar_elevation"],
        daytime_elevation_deg=daytime_elevation_deg,
        upper_ratio=upper_ratio,
    )


def build_rolling_4h_eval_frame(
    panel_df: pd.DataFrame,
    daily_cap_df: pd.DataFrame,
    val_start: str | pd.Timestamp,
    val_end: str | pd.Timestamp,
    horizon_steps: int = 16,
    daytime_elevation_deg: float = 0.0,
    upper_ratio: float = 1.15,
) -> pd.DataFrame:
    """构建严格因果的 4 小时（16 步）滚动起源评测表，并同步产出 ``B0_4h`` 与 ``B1_24h`` 基线预测。

    强制执行的 3 条时间因果铁律：
    1. **左闭右开区间 ``[t, t+15m)`` 约束**：在触发时刻 ``issue_time = t0``，当前区间 ``[t0, t0+15m)`` 尚未结束，
       最新完整可得的实测功率必为 ``obs_time = t0 - 15min``；第 ``h`` 步（``h = 1..16``）预测目标时刻为
       ``timestamp = t0 + (h - 1) * 15min = obs_time + h * 15min``。
    2. **起报日容量因果约束**：装机与限电参数按 ``issue_time.normalize()`` 映射（仅用 ``<= issue_date - 1`` 历史），
       阻止夜间 23:00 起报次日 00:00~02:45 时偷看次日容量。
    3. **``B0_4h`` 实测晴空持续外推与退化**：用 ``obs_time`` 时刻的实测晴空出力比外推至目标时刻 ``cs_ghi``；
       若 ``obs_time`` 处于夜间、极低太阳角（``< 5°`` 或 ``cs_ghi < 50``）、缺失、故障或限电状态，则自动平滑退回 ``B1_24h``。
    """
    from .capacity import attach_issue_date_causal_capacity

    v_start = pd.Timestamp(val_start).normalize()
    v_end = pd.Timestamp(val_end).normalize()
    # 往前多留 1 天缓冲，确保 val_start 凌晨 00:00 起报时可以向前回溯 obs_time
    pad_start = v_start - pd.Timedelta(days=1)

    sub = panel_df[(panel_df["date"] >= pad_start) & (panel_df["date"] <= v_end)].copy()
    sub = sub.sort_values(["station_id", "timestamp"]).reset_index(drop=True)

    # 仅使用 <= obs_time 瞬时可得的因果状态判断实时观测是否可用
    # （严禁依赖整日事后统计列 is_abnormal_zero_day / is_site_outage，杜绝日内前瞻）
    obs_usable = (
        sub["active_power_kw"].notna()
        & (sub["active_power_kw"] > 0.05)
        & (~sub["is_night"])
        & (sub["solar_elevation"] >= 5.0)
        & (sub["cs_ghi"] >= 50.0)
        & (sub["power_norm"].fillna(0.0) <= 1.8)
    )
    for flag_col in ("is_raw_missing", "is_fault_status", "is_curtailed_point", "is_rooftop_gateway_outage"):
        if flag_col in sub.columns:
            flag_b = sub[flag_col].astype("boolean").fillna(False).to_numpy(dtype=bool)
            obs_usable = obs_usable & (~flag_b)
    sub["kt_obs_rt"] = np.where(
        obs_usable,
        np.clip(sub["power_norm"] / (sub["cs_ghi"] / 1000.0), 0.0, 1.25),
        np.nan,
    )
    sub["obs_valid_rt"] = obs_usable.astype(bool)

    pieces = []
    for h in range(1, horizon_steps + 1):
        # 对任意目标时刻 timestamp，第 h 步对应的触发时刻为 timestamp - (h-1)*15m，
        # 最新已完结实测时刻为 timestamp - h*15m，恰好对应按站点分组后的 shift(h)
        g = sub.groupby("station_id", sort=False)
        ts_obs = g["timestamp"].shift(h)
        step_ok = (sub["timestamp"] - ts_obs) == pd.Timedelta(minutes=15 * h)

        in_val = (sub["date"] >= v_start) & (sub["date"] <= v_end) & sub["is_valid_eval_net"] & step_ok
        part = sub.loc[
            in_val,
            [
                "station_id",
                "area_group",
                "inverter_model",
                "rated_kw",
                "timestamp",
                "date",
                "active_power_kw",
                "solar_elevation",
                "cs_ghi",
                "ssrd_kt",
                "tcc",
                "c_eff_channel_a_kw",
                "p_clip_channel_a_kw",
            ],
        ].copy()
        # 必须使用 int16：避免 int8 在 horizon_h * 15（如 9*15=135 > 127）时发生整数溢出
        part["horizon_h"] = np.int16(h)
        part["issue_time"] = part["timestamp"] - pd.Timedelta(minutes=15 * (h - 1))
        part["obs_time"] = part["timestamp"] - pd.Timedelta(minutes=15 * h)
        part["kt_obs_t0"] = g["kt_obs_rt"].shift(h).loc[in_val].to_numpy(dtype="float32")
        part["obs_valid_t0"] = g["obs_valid_rt"].shift(h).loc[in_val].fillna(False).to_numpy(dtype=bool)
        pieces.append(part)

    rdf = pd.concat(pieces, ignore_index=True)

    # 挂载严格按 issue_date 对齐的因果装机与限电上限
    rdf = attach_issue_date_causal_capacity(rdf, daily_cap_df, issue_time_col="issue_time")
    rdf["c_eff_eval_kw"] = rdf["c_eff_issue_causal_kw"].fillna(rdf["c_eff_channel_a_kw"])
    rdf["p_clip_eval_kw"] = rdf["p_clip_issue_causal_kw"].fillna(rdf["p_clip_channel_a_kw"])

    # 24h 纯气象物理基线 B1_24h（作为 4h 预见期远端的对照标杆）
    y_norm_b1 = rdf["ssrd_kt"].to_numpy(dtype="float64") / 1000.0
    rdf["pred_b1_24h"] = postprocess_power(
        y_norm_b1,
        rdf["c_eff_eval_kw"],
        rdf["p_clip_eval_kw"],
        rdf["rated_kw"],
        rdf["solar_elevation"],
        daytime_elevation_deg=daytime_elevation_deg,
        upper_ratio=upper_ratio,
    ).astype("float32")

    # 4h 超短期实测晴空持续基线 B0_4h（obs_time 不可用时无缝回退至 B1_24h）
    y_norm_pers = rdf["kt_obs_t0"].to_numpy(dtype="float64") * (rdf["cs_ghi"].to_numpy(dtype="float64") / 1000.0)
    y_norm_b0_4h = np.where(rdf["obs_valid_t0"].to_numpy(dtype=bool) & np.isfinite(y_norm_pers), y_norm_pers, y_norm_b1)
    rdf["pred_b0_4h"] = postprocess_power(
        y_norm_b0_4h,
        rdf["c_eff_eval_kw"],
        rdf["p_clip_eval_kw"],
        rdf["rated_kw"],
        rdf["solar_elevation"],
        daytime_elevation_deg=daytime_elevation_deg,
        upper_ratio=upper_ratio,
    ).astype("float32")

    return rdf
