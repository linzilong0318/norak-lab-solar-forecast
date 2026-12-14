"""逆变器底层遥测清洗、10× 电流 Bug 修复与严格因果的通道 A 硬件段有效容量估计模块。

核心物理设计：
1. 楼顶 3 台（24 路 PV 组串电流）：自动修复 >35A 的 10× 采集倍率 Bug，按日计算等效满流组串数
   eff_string_eq，乘以因果单串标准容量得到硬件有效容量 C_eff；
2. 停车场 4 台（2 路 MPPT 电压/电流）：引入温度补偿直流电压 V_25C = V_max + 2.2*(T_amb - 25)
   零误报分离主动限功率削顶点；以施密特滞回状态机锁定南-1底层硬件斜率并追踪削顶上限 P_clip；
   对正常机采用拓扑段内晴亮高太阳高度角扩展中位数估计硬件常数容量（避免把冬季遮挡混入容量）；
3. 严格因果防泄露：所有因果输出仅依赖 <= d-1 日遥测（零 .bfill()、零前瞻），并支持按起报日截断跨午夜预测。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# 各型号逆变器已知故障与正午异常待机/自检状态枚举值
FAULT_CODES = {"故障", "1", "5", "1536"}
STANDBY_CODES = {"待机", "自检"}
# 冷启动第 0 日无历史遥测时的纯物理常数先验（杜绝向未来偷看）
DEFAULT_KW_PER_STRING = 7.5
DEFAULT_PARKING_PRIOR_KW = 21.0


def _as_bool_series(s: pd.Series, fill: bool = False) -> pd.Series:
    """将可能含缺失值或 object 类型的布尔列安全转换为严格 numpy bool，避免 pandas 3.x ``~object`` 静默失效。"""
    return pd.Series(s.astype("boolean").fillna(fill).to_numpy(dtype=bool), index=s.index, dtype=bool)


def fix_rooftop_10x_current_bug(
    pv_i: pd.DataFrame,
    threshold_a: float = 25.0,
) -> tuple[pd.DataFrame, dict[str, Any] | None]:
    """严格按日因果的物理守卫：自动修复楼顶 24 路 PV 电流 10× 采集倍率 Bug。

    晶硅光伏单路组串满发电流物理上不超过 20 A（全站历史正常峰值 18.5 A），
    而 10× 故障期间即便阴雨天单日峰值也达 27~33 A。
    按自然日独立判定（零跨日前瞻，离线与线上日度更新 100% 一致）：
    凡当日任意组串电流超过 ``threshold_a``，即将当日全部 24 路电流统一除以 10 还原。
    """
    pv_fixed = pv_i.copy()
    row_max_i = pv_fixed.max(axis=1)
    day_max_i = row_max_i.groupby(pv_fixed.index.normalize()).transform("max")
    in_bug_day = day_max_i > threshold_a
    n_trigger_rows = int((row_max_i > threshold_a).sum())
    if not bool(in_bug_day.any()):
        return pv_fixed, None

    bug_days = pd.DatetimeIndex(pv_fixed.index[in_bug_day].normalize().unique()).sort_values()
    max_before = float(row_max_i.loc[in_bug_day].max())
    pv_fixed.loc[in_bug_day] = pv_fixed.loc[in_bug_day] / 10.0
    max_after = float(pv_fixed.loc[in_bug_day].max().max())
    audit = {
        "bug_start_date": str(bug_days.min().date()),
        "bug_end_date": str(bug_days.max().date()),
        "affected_days": int(len(bug_days)),
        "trigger_rows_gt_threshold": n_trigger_rows,
        "window_total_rows": int(in_bug_day.sum()),
        "max_pv_i_before_a": round(max_before, 2),
        "max_pv_i_after_a": round(max_after, 2),
    }
    return pv_fixed, audit


def load_and_clean_inverters(
    cfg: dict[str, Any],
    raw_inverters_dir: Path,
    astro_df: pd.DataFrame,
    weather_cal_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    """加载全部活跃逆变器原始 .csv.gz，完成单位统一、10× 修复、15min 左对齐重采样与异常掩码标记。"""
    site_tz = cfg["site"]["timezone"]
    stations_cfg = cfg["stations"]
    active_stations = [k for k, v in stations_cfg.items() if v.get("active", True)]
    v_curtail_thr = float(cfg.get("capacity", {}).get("v_25c_curtail_threshold_v", 660.0))

    inverter_15m_list: list[pd.DataFrame] = []
    daily_telemetry_list: list[pd.DataFrame] = []
    bug_audit_records: list[dict[str, Any]] = []
    station_summary: list[dict[str, Any]] = []

    for station_name in active_stations:
        scfg = stations_cfg[station_name]
        rated_kw = float(scfg["rated_kw"])
        area_group = scfg["area_group"]
        inv_model = scfg["inverter_model"]
        device_id = scfg["device_id"]

        matches = list(raw_inverters_dir.glob(f"{station_name}_*.csv.gz"))
        if len(matches) != 1:
            raise FileNotFoundError(f"逆变器 {station_name} 应对应唯一原始文件，实际找到: {matches}")

        # 1) 读取原始数据、统一转换至北京时间并按时间戳去重
        df = pd.read_csv(matches[0], compression="gzip", encoding="utf-8-sig", low_memory=False)
        df["timestamp"] = (
            pd.to_datetime(df["日期"], errors="coerce").dt.tz_convert(site_tz).dt.tz_localize(None)
        )
        raw_rows = len(df)
        df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
        dup_rows = int(df["timestamp"].duplicated().sum())
        df = df.drop_duplicates(subset=["timestamp"], keep="last").set_index("timestamp")

        # 2) 统一有功功率单位为 kW（停车场与楼顶-1 原始为 W，楼顶-2/3 原始为 kW）
        if "有功功率(kW)" in df.columns:
            df["active_power_kw"] = pd.to_numeric(df["有功功率(kW)"], errors="coerce").clip(lower=0.0)
        else:
            df["active_power_kw"] = (
                pd.to_numeric(df["有功功率(W)"], errors="coerce") / 1000.0
            ).clip(lower=0.0)

        # 3) 解析逆变器运行状态（楼顶-3 无状态列，默认非故障；同步记录待机/自检占比用于识别正午异常待机）
        status_col = "运行状态" if "运行状态" in df.columns else ("逆变器状态" if "逆变器状态" in df.columns else None)
        if status_col is not None:
            st_str = df[status_col].astype(str).str.strip()
            df["is_fault_raw"] = st_str.isin(FAULT_CODES).astype("float32")
            df["is_standby_raw"] = st_str.isin(STANDBY_CODES).astype("float32")
        else:
            df["is_fault_raw"] = np.float32(0.0)
            df["is_standby_raw"] = np.float32(0.0)

        # 4) 分机型提取通道 A 底层直流遥测
        is_rooftop = area_group == "楼顶"
        if is_rooftop:
            # 楼顶机型：先按日因果修复 10× 电流 Bug，再计算日正午等效满流组串数 eff_string_eq
            pv_i_cols = [c for c in df.columns if c.startswith("PV") and "电流" in c]
            pv_i = df[pv_i_cols].apply(pd.to_numeric, errors="coerce")
            pv_i, bug_rec = fix_rooftop_10x_current_bug(pv_i, threshold_a=25.0)
            if bug_rec is not None:
                bug_audit_records.append({"station_id": station_name, **bug_rec})

            pv_i_pos = pv_i.clip(lower=0.0)
            df["sum_pv_current_a"] = pv_i_pos.sum(axis=1)
            df["pv_input_power_kw"] = pd.to_numeric(df["PV侧输入总功率(kW)"], errors="coerce").clip(lower=0.0)
            for col in ("pv_max_v", "pv1_v", "pv2_v", "pv1_i", "pv2_i", "mppt1_kw", "mppt2_kw"):
                df[col] = np.nan

            # 取每日正午 (10:00~13:59) 各路组串 P90 电流，以有效活跃串中位数 ref_i 归一化求和
            # 优点：对单路双串并联（2×电流，如楼顶-2 2025-12-27）具备天然抗干扰能力，
            #       自动按电流占比折算弱串（如楼顶-3 PV13 ≈ 1/3 串）与并联通道（上限 2.05 串），且完全不受季节辐照度影响
            mid_pv = pv_i_pos[(pv_i_pos.index.hour >= 10) & (pv_i_pos.index.hour <= 13)]
            daily_p90 = mid_pv.groupby(mid_pv.index.normalize()).quantile(0.90)

            def _active_median_ref(row: pd.Series) -> float:
                vals = row.dropna().to_numpy(dtype="float64")
                if len(vals) < 3:
                    return np.nan
                max_v = float(np.max(vals))
                act = vals[vals > max(0.8, 0.15 * max_v)]
                if len(act) < 3:
                    return np.nan
                return float(np.median(act))

            ref_i = daily_p90.apply(_active_median_ref, axis=1)
            obs_str = ref_i >= 2.5
            active_cnt = daily_p90.gt(np.maximum(0.8, 0.15 * ref_i), axis=0).sum(axis=1).astype("float64")
            eff_eq = daily_p90.div(ref_i, axis=0).clip(0.0, 2.05)
            eff_eq = eff_eq.where(daily_p90.gt(np.maximum(0.5, 0.10 * ref_i), axis=0), 0.0).sum(axis=1)
            active_cnt = active_cnt.where(obs_str, np.nan)
            eff_eq = eff_eq.where(obs_str, np.nan)

            day_tel = pd.DataFrame(
                {
                    "date": daily_p90.index,
                    "station_id": station_name,
                    "telemetry_observable": obs_str.values,
                    "ref_string_i_p90": ref_i.values,
                    "active_string_count": active_cnt.values,
                    "eff_string_eq": eff_eq.values,
                }
            )
        else:
            # 停车场 30 kW 机型：提取 2 路 MPPT 电压/电流/功率遥测
            for col_src, col_dst in [
                ("PV1 电压(V)", "pv1_v"),
                ("PV2 电压(V)", "pv2_v"),
                ("PV1 电流(A)", "pv1_i"),
                ("PV2 电流(A)", "pv2_i"),
            ]:
                df[col_dst] = pd.to_numeric(df[col_src], errors="coerce").clip(lower=0.0)
            df["mppt1_kw"] = (pd.to_numeric(df["MPPT1 功率(W)"], errors="coerce") / 1000.0).clip(lower=0.0)
            df["mppt2_kw"] = (pd.to_numeric(df["MPPT2 功率(W)"], errors="coerce") / 1000.0).clip(lower=0.0)
            df["pv_input_power_kw"] = df["mppt1_kw"].fillna(0.0) + df["mppt2_kw"].fillna(0.0)
            df["sum_pv_current_a"] = df["pv1_i"].fillna(0.0) + df["pv2_i"].fillna(0.0)
            df["pv_max_v"] = df[["pv1_v", "pv2_v"]].max(axis=1)

            mid_pk = df[(df.index.hour >= 10) & (df.index.hour <= 13) & (df["active_power_kw"] > 0.5)]
            g_pk = mid_pk.groupby(mid_pk.index.normalize())
            day_tel = pd.DataFrame(
                {
                    "date": g_pk.size().index,
                    "station_id": station_name,
                    "telemetry_observable": (g_pk.size() >= 6).values,
                    "ref_string_i_p90": np.nan,
                    "active_string_count": np.nan,
                    "eff_string_eq": np.nan,
                }
            )

        # 5) 统一左对齐 15 分钟重采样 [t, t+15min)，并记录每个 15min 窗内的原始采样点数
        agg_cols = [
            "active_power_kw",
            "pv_input_power_kw",
            "sum_pv_current_a",
            "pv_max_v",
            "pv1_v",
            "pv2_v",
            "pv1_i",
            "pv2_i",
            "mppt1_kw",
            "mppt2_kw",
            "is_fault_raw",
            "is_standby_raw",
        ]
        res = df[agg_cols].resample("15min", label="left", closed="left").mean()
        res["n_raw_samples"] = (
            df["active_power_kw"].resample("15min", label="left", closed="left").count().astype("int16")
        )

        # 按该逆变器实际观测起止日展开完整自然日 (00:00 ~ 23:45)，确保时间网格严格连续无跳空
        st_start_day = df.index.min().normalize()
        st_end_day = df.index.max().normalize()
        st_grid = pd.date_range(
            st_start_day, st_end_day + pd.Timedelta(hours=23, minutes=45), freq="15min", name="timestamp"
        )
        res = res.reindex(st_grid)
        res["n_raw_samples"] = res["n_raw_samples"].fillna(0).astype("int16")

        el = astro_df["solar_elevation"].reindex(st_grid)
        res["dc_ac_eff"] = np.where(
            (res["active_power_kw"] > 0.5) & (res["pv_input_power_kw"] > 0.5),
            (res["active_power_kw"] / res["pv_input_power_kw"]).clip(0.0, 1.2),
            np.nan,
        )

        # 6) 严格分离“夜间休眠补零”与“白天缺失/故障/正午异常待机”：白天缺失绝不补零
        is_night = el <= 0.0
        is_raw_missing = res["n_raw_samples"] == 0
        res["is_night"] = is_night.to_numpy(dtype=bool)
        res["is_raw_missing"] = is_raw_missing.to_numpy(dtype=bool)
        res["is_night_zero_filled"] = (is_night & is_raw_missing).to_numpy(dtype=bool)
        res.loc[is_night & is_raw_missing, "active_power_kw"] = 0.0
        # 严格过滤白天任意部分故障 15 分钟格 (> 0.0) 以及高太阳高度角 (> 15°) 下的异常待机/自检 (> 50%)
        is_any_fault = (~is_night) & (res["is_fault_raw"].fillna(0.0) > 0.0)
        is_midday_standby = (el > 15.0) & (res["is_standby_raw"].fillna(0.0) > 0.5)
        res["is_midday_standby"] = is_midday_standby.to_numpy(dtype=bool)
        res["is_fault_status"] = (is_any_fault | is_midday_standby).to_numpy(dtype=bool)

        # 7) 停车场温度补偿直流电压判据：消除冬季低温引起的正常 MPP 电压自然抬升（-2.2 V/°C）
        if not is_rooftop:
            t_amb = weather_cal_df["t2m_c"].reindex(st_grid).fillna(25.0)
            res["pv_max_v_25c"] = res["pv_max_v"] + 2.2 * (t_amb - 25.0)
            res["pv1_v_25c"] = res["pv1_v"] + 2.2 * (t_amb - 25.0)
            res["pv2_v_25c"] = res["pv2_v"] + 2.2 * (t_amb - 25.0)
            res["is_curtailed_point"] = (
                (~is_night) & (res["pv_max_v_25c"] > v_curtail_thr) & (res["active_power_kw"] > 0.5)
            ).values
        else:
            res["pv_max_v_25c"] = np.nan
            res["pv1_v_25c"] = np.nan
            res["pv2_v_25c"] = np.nan
            res["is_curtailed_point"] = False

        res["station_id"] = station_name
        res["device_id"] = device_id
        res["area_group"] = area_group
        res["inverter_model"] = inv_model
        res["rated_kw"] = np.float32(rated_kw)
        res["date"] = res.index.normalize()

        inverter_15m_list.append(res.reset_index())
        daily_telemetry_list.append(day_tel)
        station_summary.append(
            {
                "station_id": station_name,
                "area_group": area_group,
                "inverter_model": inv_model,
                "rated_kw": rated_kw,
                "raw_rows": raw_rows,
                "dup_rows": dup_rows,
                "date_range": f"{st_start_day.date()} ~ {st_end_day.date()}",
                "total_15m_rows": len(res),
                "night_zero_filled": int(res["is_night_zero_filled"].sum()),
                "day_missing": int(((~res["is_night"]) & res["is_raw_missing"]).sum()),
                "day_fault": int(res["is_fault_status"].sum()),
                "day_midday_standby": int(res["is_midday_standby"].sum()),
                "curtailed_points": int(res["is_curtailed_point"].sum()),
            }
        )

    inv_panel = pd.concat(inverter_15m_list, ignore_index=True)
    daily_tel_all = pd.concat(daily_telemetry_list, ignore_index=True)

    # 8) 自动识别区域级楼顶共享网关断联（楼顶 3 台白天同时无原始采样）
    roof_sub = inv_panel[(inv_panel["area_group"] == "楼顶") & (~inv_panel["is_night"])]
    roof_miss_cnt = roof_sub.groupby("timestamp")["is_raw_missing"].agg(["sum", "count"])
    roof_gw_ts = set(roof_miss_cnt[(roof_miss_cnt["count"] == 3) & (roof_miss_cnt["sum"] == 3)].index)
    inv_panel["is_rooftop_gateway_outage"] = (inv_panel["area_group"] == "楼顶") & inv_panel["timestamp"].isin(
        roof_gw_ts
    )

    # 9) 自动识别单机异常零发电日（晴亮白天有效观测存在但 P90 < 1.5% 额定）及全站同步停运日（>= 5 台同时异常）
    #    注：与部分缺测解耦（不再因 present_ratio < 0.5 误杀正常部分缺测日；缺测时段已由 active_power_kw.notna() 逐点剔除）
    inv_panel["ssrd_kt_cal"] = inv_panel["timestamp"].map(weather_cal_df["ssrd_kt"])
    inv_panel["kt_ec_cal"] = inv_panel["timestamp"].map(weather_cal_df["kt_ec"])
    inv_panel["solar_elevation_cal"] = inv_panel["timestamp"].map(astro_df["solar_elevation"])

    midday_bright = (
        (~inv_panel["is_night"])
        & (inv_panel["solar_elevation_cal"] > 10.0)
        & (inv_panel["ssrd_kt_cal"] > 120.0)
    )
    day_perf = (
        inv_panel[midday_bright]
        .groupby(["station_id", "date"])
        .agg(
            n_bright=("active_power_kw", "size"),
            n_present=("active_power_kw", lambda x: int(x.notna().sum())),
            p_p90=("active_power_kw", lambda x: float(x.quantile(0.90)) if x.notna().any() else np.nan),
            rated_kw=("rated_kw", "first"),
        )
        .reset_index()
    )
    day_perf["present_ratio"] = day_perf["n_present"] / day_perf["n_bright"]
    day_perf["is_abnormal_zero_day"] = (
        (day_perf["n_bright"] >= 8)
        & (day_perf["n_present"] >= 1)
        & (day_perf["p_p90"] < 0.015 * day_perf["rated_kw"])
    )
    site_zero = day_perf.groupby("date")["is_abnormal_zero_day"].agg(["sum", "count"])
    site_outage_dates = set(site_zero[(site_zero["count"] >= 5) & (site_zero["sum"] >= 5)].index)

    inv_panel = inv_panel.merge(
        day_perf[["station_id", "date", "is_abnormal_zero_day"]],
        on=["station_id", "date"],
        how="left",
    )
    # 显式转换为纯 numpy bool，彻底修复 pandas 3.x 中 left-merge 后 object-dtype 布尔列取反失效 Bug
    inv_panel["is_abnormal_zero_day"] = _as_bool_series(inv_panel["is_abnormal_zero_day"], fill=False)
    inv_panel["is_site_outage"] = inv_panel["date"].isin(site_outage_dates).astype(bool)

    return inv_panel, daily_tel_all, bug_audit_records, station_summary


def estimate_channel_a_capacity(
    inv_panel: pd.DataFrame,
    daily_tel_all: pd.DataFrame,
    astro_df: pd.DataFrame,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """通道 A 严格因果（仅使用 <= d-1 日）硬件段有效容量与削顶上限估计器。

    四大工程红线（已由 tests/test_causality.py 自动化锁死）：
    1. 零未来前瞻：严禁 .bfill() 或 head() 前瞻，第 0 日采用纯物理常数先验；
    2. 拓扑段内硬件常数容量：停车场不再使用 60 日滑动窗吸收季节变化，改用拓扑段内晴亮高太阳日扩展中位数，
       同时对冬季低高度角旁路二极管遮挡设保护阈值，彻底消除南-2/北-5 冬季误重置；
    3. 施密特滞回限功率状态机：进入限功率（如南-1）后锁定底层硬件斜率，仅因果更新削顶上限 P_clip；
    4. 非削顶机削顶上限设为 1.15 * rated_kw，避免误截断北-5 满容期 33.6 kW 短时超发。
    """
    stations_cfg = cfg["stations"]
    active_stations = [k for k, v in stations_cfg.items() if v.get("active", True)]
    cap_cfg = cfg.get("capacity", {})
    south1_prior = float(cap_cfg.get("south1_hardware_slope_kw", 20.8))
    upper_ratio = float(cfg.get("evaluation", {}).get("postprocess_upper_ratio", 1.15))

    # 每日最大太阳高度角：上海松江夏至约 82°、春秋分约 59°、冬至约 35.5°；>=45° 约覆盖 2 月中旬至 11 月初
    day_max_el = astro_df["solar_elevation"].groupby(astro_df.index.normalize()).max()

    # 仅在晴亮正午未削顶时段计算硬件容量日观测，避免阴雨天预报误差干扰硬件标定
    is_night_b = _as_bool_series(inv_panel["is_night"], fill=False)
    is_raw_miss_b = _as_bool_series(inv_panel["is_raw_missing"], fill=False)
    is_fault_b = _as_bool_series(inv_panel["is_fault_status"], fill=False)
    is_abn_zero_b = _as_bool_series(inv_panel["is_abnormal_zero_day"], fill=False)
    is_site_out_b = _as_bool_series(inv_panel["is_site_outage"], fill=False)
    is_curt_b = _as_bool_series(inv_panel["is_curtailed_point"], fill=False)

    mid_bright = (
        (~is_night_b)
        & (inv_panel["solar_elevation_cal"] >= 25.0)
        & (inv_panel["ssrd_kt_cal"] >= 350.0)
        & (inv_panel["kt_ec_cal"] >= 0.55)
        & (~is_raw_miss_b)
        & (~is_fault_b)
        & (~is_abn_zero_b)
        & (~is_site_out_b)
        & (inv_panel["active_power_kw"] > 0.5)
    )
    nc = inv_panel.loc[
        mid_bright & (~is_curt_b),
        [
            "station_id",
            "date",
            "active_power_kw",
            "ssrd_kt_cal",
            "pv1_i",
            "pv2_i",
            "pv1_v_25c",
            "pv2_v_25c",
        ],
    ].copy()
    nc["c_ac_inst"] = nc["active_power_kw"] / (nc["ssrd_kt_cal"] / 1000.0)
    nc["i1_norm"] = nc["pv1_i"] / (nc["ssrd_kt_cal"] / 1000.0)
    nc["i2_norm"] = nc["pv2_i"] / (nc["ssrd_kt_cal"] / 1000.0)
    # MPPT1 电流占比 I1/(I1+I2) 完全不依赖辐照度，是极稳健的硬件接线拓扑指纹
    nc["i1_share"] = np.where(
        (nc["pv1_i"] + nc["pv2_i"]) > 1.0,
        nc["pv1_i"] / (nc["pv1_i"] + nc["pv2_i"]),
        np.nan,
    )

    daily_nc = (
        nc.groupby(["station_id", "date"])
        .agg(
            n_nc_obs=("c_ac_inst", "size"),
            c_ac_day_obs=("c_ac_inst", "median"),
            i1_norm_day=("i1_norm", "median"),
            i2_norm_day=("i2_norm", "median"),
            i1_share_day=("i1_share", "median"),
            pv1_v25_day=("pv1_v_25c", "median"),
            pv2_v25_day=("pv2_v_25c", "median"),
        )
        .reset_index()
    )

    # 统计每日温度补偿高压削顶占比及削顶期有功功率 P90（即当日削顶天花板）
    mid_obs_all = (
        (~is_night_b)
        & (inv_panel["solar_elevation_cal"] > 15.0)
        & (~is_raw_miss_b)
        & (inv_panel["active_power_kw"] > 0.5)
    )
    daily_curt_ratio = (
        inv_panel.loc[mid_obs_all]
        .groupby(["station_id", "date"])
        .agg(n_mid_obs=("is_curtailed_point", "size"), curtail_v25_ratio=("is_curtailed_point", "mean"))
        .reset_index()
    )
    daily_curt = (
        inv_panel.loc[mid_obs_all & is_curt_b]
        .groupby(["station_id", "date"])
        .agg(
            n_curt_obs=("active_power_kw", "size"),
            p_clip_day_p90=("active_power_kw", lambda x: float(x.quantile(0.90))),
        )
        .reset_index()
    )

    daily_records: list[pd.DataFrame] = []
    for st in active_stations:
        scfg = stations_cfg[st]
        rated_kw = float(scfg["rated_kw"])
        is_rooftop = scfg["area_group"] == "楼顶"
        unclipped_cap = rated_kw * upper_ratio

        st_dates = pd.date_range(
            inv_panel.loc[inv_panel["station_id"] == st, "date"].min(),
            inv_panel.loc[inv_panel["station_id"] == st, "date"].max(),
            freq="D",
        )
        ddf = pd.DataFrame({"date": st_dates, "station_id": st})
        ddf["day_max_elev"] = ddf["date"].map(day_max_el).astype("float32")
        ddf = ddf.merge(daily_tel_all[daily_tel_all["station_id"] == st], on=["station_id", "date"], how="left")
        ddf = ddf.merge(daily_nc[daily_nc["station_id"] == st], on=["station_id", "date"], how="left")
        ddf = ddf.merge(daily_curt_ratio[daily_curt_ratio["station_id"] == st], on=["station_id", "date"], how="left")
        ddf = ddf.merge(daily_curt[daily_curt["station_id"] == st], on=["station_id", "date"], how="left")

        ddf["telemetry_observable"] = _as_bool_series(ddf["telemetry_observable"], fill=False)
        ddf["curtail_v25_ratio"] = ddf["curtail_v25_ratio"].fillna(0.0)
        ddf["n_mid_obs"] = ddf["n_mid_obs"].fillna(0).astype(int)
        ddf["n_nc_obs"] = ddf["n_nc_obs"].fillna(0).astype(int)
        ddf["n_curt_obs"] = ddf["n_curt_obs"].fillna(0).astype(int)

        n_days = len(ddf)
        if is_rooftop:
            # === 楼顶 3 机：段内因果中位数等效组串数（2 日确认防单日伪尖峰）× 因果单串标准容量 ===
            prior_str = round(rated_kw * 0.72 / DEFAULT_KW_PER_STRING, 1)
            eff_causal = np.zeros(n_days, dtype="float64")
            act_causal = np.zeros(n_days, dtype="float64")
            kw_str_causal = np.zeros(n_days, dtype="float64")
            seg_id = np.zeros(n_days, dtype="int32")
            topo_reset = np.zeros(n_days, dtype=bool)

            cur_eff = prior_str
            cur_act = float(round(prior_str))
            cur_seg = 0
            seg_anchor: float | None = None
            seg_eff_hist: list[float] = []
            seg_act_hist: list[float] = []
            pending_eff: float | None = None
            pending_act: float | None = None
            kw_hist_hi: list[float] = []
            kw_hist_all: list[float] = []

            for i in range(n_days):
                # Step A（严格因果）：输出当日 i 的估计值，仅使用 <= i-1 历史状态
                eff_causal[i] = cur_eff
                act_causal[i] = cur_act
                if len(kw_hist_hi) >= 5:
                    kw_str_causal[i] = float(np.median(kw_hist_hi))
                elif len(kw_hist_all) >= 1:
                    k_n = len(kw_hist_all)
                    kw_str_causal[i] = (k_n * float(np.median(kw_hist_all)) + 2.0 * DEFAULT_KW_PER_STRING) / (
                        k_n + 2.0
                    )
                else:
                    kw_str_causal[i] = DEFAULT_KW_PER_STRING
                seg_id[i] = cur_seg

                # Step B：当日 i 结束后，用当日组串遥测更新状态供 >= i+1 日使用
                row = ddf.iloc[i]
                if pd.notna(row["eff_string_eq"]) and float(row["eff_string_eq"]) >= 1.0:
                    new_eff = float(row["eff_string_eq"])
                    new_act = float(row["active_string_count"]) if pd.notna(row["active_string_count"]) else np.nan
                    if seg_anchor is None:
                        seg_eff_hist = [new_eff]
                        seg_anchor = new_eff
                        cur_eff = new_eff
                        if np.isfinite(new_act):
                            seg_act_hist = [new_act]
                            cur_act = new_act
                    elif abs(new_eff - seg_anchor) >= 0.8:
                        # 需连续 2 个可观测日处于同一新阶跃档位 (差值 < 1.2 串) 才确认拓扑变更，吸收单日瞬时毛刺
                        if pending_eff is not None and abs(new_eff - pending_eff) < 1.2:
                            cur_seg += 1
                            topo_reset[i] = True
                            seg_eff_hist = [pending_eff, new_eff]
                            seg_anchor = float(np.median(seg_eff_hist))
                            cur_eff = seg_anchor
                            if pending_act is not None and np.isfinite(new_act):
                                seg_act_hist = [pending_act, new_act]
                                cur_act = float(np.median(seg_act_hist))
                            elif np.isfinite(new_act):
                                seg_act_hist = [new_act]
                                cur_act = new_act
                            pending_eff = None
                            pending_act = None
                        else:
                            pending_eff = new_eff
                            pending_act = new_act if np.isfinite(new_act) else None
                    else:
                        pending_eff = None
                        pending_act = None
                        seg_eff_hist.append(new_eff)
                        seg_anchor = float(np.median(seg_eff_hist))
                        cur_eff = seg_anchor
                        if np.isfinite(new_act):
                            seg_act_hist.append(new_act)
                            cur_act = float(np.median(seg_act_hist))

                    if row["n_nc_obs"] >= 6 and pd.notna(row["c_ac_day_obs"]) and new_eff >= 2.0:
                        k_obs = float(row["c_ac_day_obs"]) / new_eff
                        if 3.0 <= k_obs <= 12.0:
                            kw_hist_all.append(k_obs)
                            if float(row["day_max_elev"]) >= 45.0:
                                kw_hist_hi.append(k_obs)

            ddf["eff_string_eq_causal"] = eff_causal
            ddf["active_string_count_causal"] = act_causal
            ddf["kw_per_str_causal"] = kw_str_causal
            ddf["c_eff_channel_a_kw"] = np.clip(eff_causal * kw_str_causal, 1.0, unclipped_cap)
            ddf["is_curtailment_regime_causal"] = False
            ddf["p_clip_channel_a_kw"] = unclipped_cap
            ddf["topo_segment_id"] = seg_id
            ddf["channel_a_topo_reset"] = topo_reset
        else:
            # === 停车场 4 机：硬件段拓扑追踪 + 施密特滞回限功率削顶 ===
            prior_c = south1_prior if st == "停车场南-1号光伏" else DEFAULT_PARKING_PRIOR_KW
            c_eff = np.zeros(n_days, dtype="float64")
            p_clip = np.full(n_days, unclipped_cap, dtype="float64")
            is_curt = np.zeros(n_days, dtype=bool)
            seg_id = np.zeros(n_days, dtype="int32")
            topo_reset = np.zeros(n_days, dtype=bool)

            cur_seg = 0
            in_curt_state = False
            seg_c_hi: list[float] = []
            seg_c_all: list[float] = []
            seg_v1: list[float] = []
            seg_v2: list[float] = []
            seg_sh: list[float] = []
            seg_isum: list[float] = []
            recent_curt: list[float] = []
            recent_clip: list[float] = []
            consec_v = 0
            consec_sh = 0
            consec_i = 0

            for i in range(n_days):
                # Step A（严格因果）：用 <= i-1 历史输出当日容量与削顶上限
                if len(seg_c_hi) >= 5:
                    c_eff[i] = float(np.median(seg_c_hi))
                elif len(seg_c_all) >= 1:
                    c_eff[i] = float(np.median(seg_c_all))
                else:
                    c_eff[i] = prior_c
                seg_id[i] = cur_seg

                # 施密特滞回判断限功率状态：近 10 日 >=30% 触发进入；近 14 日 <5% 才退出
                if not in_curt_state:
                    if len(recent_curt) >= 3 and float(np.mean(recent_curt[-10:])) >= 0.30 and len(recent_clip) >= 1:
                        in_curt_state = True
                else:
                    if len(recent_curt) >= 14 and float(np.mean(recent_curt[-14:])) < 0.05:
                        in_curt_state = False

                is_curt[i] = in_curt_state
                if in_curt_state and len(recent_clip) >= 1:
                    # 若限功率档位突变 >35%（如南-1 从 3kW 切换至 10kW），快速重置削顶窗口
                    if len(recent_clip) >= 4:
                        prev_m = (
                            float(np.median(recent_clip[-14:-3]))
                            if len(recent_clip) >= 5
                            else float(recent_clip[0])
                        )
                        last3_m = float(np.median(recent_clip[-3:]))
                        if abs(last3_m - prev_m) / max(prev_m, 0.5) > 0.35:
                            recent_clip = recent_clip[-3:]
                    p_clip[i] = float(np.median(recent_clip[-14:]))
                else:
                    p_clip[i] = unclipped_cap

                # Step B：当日 i 结束后更新状态供 >= i+1 日使用
                row = ddf.iloc[i]
                if row["n_mid_obs"] >= 6:
                    recent_curt.append(1.0 if float(row["curtail_v25_ratio"]) >= 0.10 else 0.0)
                if row["n_curt_obs"] >= 4 and pd.notna(row["p_clip_day_p90"]):
                    recent_clip.append(float(row["p_clip_day_p90"]))

                # 主动限功率期间锁定底层硬件斜率，严禁零星多云低出力日拉偏硬件容量
                if in_curt_state:
                    continue

                if row["n_nc_obs"] >= 6 and pd.notna(row["c_ac_day_obs"]) and float(row["curtail_v25_ratio"]) < 0.15:
                    c_val = float(row["c_ac_day_obs"])
                    v1_val = float(row["pv1_v25_day"]) if pd.notna(row["pv1_v25_day"]) else np.nan
                    v2_val = float(row["pv2_v25_day"]) if pd.notna(row["pv2_v25_day"]) else np.nan
                    sh_val = float(row["i1_share_day"]) if pd.notna(row["i1_share_day"]) else np.nan
                    isum_val = (
                        float(row["i1_norm_day"] + row["i2_norm_day"])
                        if (pd.notna(row["i1_norm_day"]) and pd.notna(row["i2_norm_day"]))
                        else np.nan
                    )
                    hi_sun = bool(float(row["day_max_elev"]) >= 45.0)

                    # 判据 1：MPPT1 电流占比突变（高太阳日 >0.07，冬季低太阳日防局部遮挡提高至 >0.12）
                    sh_thr = 0.07 if hi_sun else 0.12
                    sh_shift = False
                    if len(seg_sh) >= 5 and np.isfinite(sh_val):
                        if abs(sh_val - float(np.median(seg_sh))) > sh_thr:
                            sh_shift = True

                    # 判据 2：温度补偿电压突变（冬季防旁路二极管导通压降，需 >38% 且伴随电流占比变化）
                    v_shift = False
                    if len(seg_v1) >= 5 and np.isfinite(v1_val) and np.isfinite(v2_val):
                        v1_ref = float(np.median(seg_v1))
                        v2_ref = float(np.median(seg_v2))
                        rel_v1 = abs(v1_val - v1_ref) / v1_ref if v1_ref > 100 else 0.0
                        rel_v2 = abs(v2_val - v2_ref) / v2_ref if v2_ref > 100 else 0.0
                        if hi_sun and (rel_v1 > 0.22 or rel_v2 > 0.22):
                            v_shift = True
                        elif (not hi_sun) and (rel_v1 > 0.38 or rel_v2 > 0.38) and sh_shift:
                            v_shift = True

                    # 判据 3：高太阳日等比例拆串（总归一化电流突变 >45% 持续 5 个晴亮日）
                    i_shift = False
                    if len(seg_isum) >= 8 and np.isfinite(isum_val) and hi_sun:
                        i_ref = float(np.median(seg_isum))
                        if i_ref > 5.0 and abs(isum_val - i_ref) / i_ref > 0.45:
                            i_shift = True

                    consec_v = consec_v + 1 if v_shift else 0
                    consec_sh = consec_sh + 1 if sh_shift else 0
                    consec_i = consec_i + 1 if i_shift else 0

                    # 新段初建期（< 5 个晴亮日）若发生 MPPT 通道投切剧变（如施工断开后重新并回，占比跳变 > 0.35），
                    # 立即重新起段，避免短暂过渡日拉偏新段有效装机
                    nascent_mppt_jump = (
                        1 <= len(seg_sh) < 5
                        and np.isfinite(sh_val)
                        and abs(sh_val - float(np.median(seg_sh))) > 0.35
                    )

                    if consec_v >= 4 or consec_sh >= 4 or consec_i >= 5 or nascent_mppt_jump:
                        # 确认发生真实硬件拓扑变更，开启新硬件段并重置段内统计池
                        cur_seg += 1
                        topo_reset[i] = True
                        seg_c_all = [c_val]
                        seg_c_hi = [c_val] if hi_sun else []
                        seg_v1 = [v1_val] if np.isfinite(v1_val) else []
                        seg_v2 = [v2_val] if np.isfinite(v2_val) else []
                        seg_sh = [sh_val] if np.isfinite(sh_val) else []
                        seg_isum = [isum_val] if (np.isfinite(isum_val) and hi_sun) else []
                        consec_v = consec_sh = consec_i = 0
                    else:
                        seg_c_all.append(c_val)
                        if hi_sun:
                            seg_c_hi.append(c_val)
                            if np.isfinite(isum_val):
                                seg_isum.append(isum_val)
                            if np.isfinite(v1_val):
                                seg_v1.append(v1_val)
                            if np.isfinite(v2_val):
                                seg_v2.append(v2_val)
                        elif len(seg_v1) < 5:
                            if np.isfinite(v1_val):
                                seg_v1.append(v1_val)
                            if np.isfinite(v2_val):
                                seg_v2.append(v2_val)
                        if np.isfinite(sh_val):
                            seg_sh.append(sh_val)

            ddf["eff_string_eq_causal"] = np.nan
            ddf["active_string_count_causal"] = np.nan
            ddf["kw_per_str_causal"] = np.nan
            # 停车场有效容量下限保护 0.15 * rated_kw（30 kW 机最低 4.5 kW），防止单路施工过渡日导致分母塌陷
            min_parking_c_eff = max(1.0, 0.15 * rated_kw)
            ddf["c_eff_channel_a_kw"] = np.clip(c_eff, min_parking_c_eff, unclipped_cap)
            ddf["is_curtailment_regime_causal"] = is_curt
            ddf["p_clip_channel_a_kw"] = np.clip(p_clip, 1.0, unclipped_cap)
            ddf["topo_segment_id"] = seg_id
            ddf["channel_a_topo_reset"] = topo_reset

        ddf["rated_kw"] = rated_kw
        ddf["area_group"] = scfg["area_group"]
        ddf["inverter_model"] = scfg["inverter_model"]
        daily_records.append(ddf)

    return pd.concat(daily_records, ignore_index=True)


def compute_fold_train_segment_capacity(
    daily_cap_df: pd.DataFrame,
    train_end_date: str | pd.Timestamp,
) -> pd.DataFrame:
    """在当前训练折内部 (date <= train_end) 计算各硬件拓扑段的稳健常数容量。

    仅用于训练标签标准化 (y_train = P / c_eff_train_segment_kw)，消除变点当天及冷启动期分母波动，
    同时严格截断于 train_end_date，杜绝任何来自验证折的未来信息泄露。
    """
    cutoff = pd.Timestamp(train_end_date).normalize()
    tr = daily_cap_df[daily_cap_df["date"] <= cutoff].copy()

    seg_med = (
        tr.groupby(["station_id", "topo_segment_id"])["c_eff_channel_a_kw"]
        .median()
        .rename("c_eff_train_segment_kw")
        .reset_index()
    )
    out = tr[["station_id", "date", "topo_segment_id", "c_eff_channel_a_kw"]].merge(
        seg_med, on=["station_id", "topo_segment_id"], how="left"
    )
    out["c_eff_train_segment_kw"] = out["c_eff_train_segment_kw"].fillna(out["c_eff_channel_a_kw"])
    return out[["station_id", "date", "c_eff_train_segment_kw"]]


def attach_issue_date_causal_capacity(
    rolling_df: pd.DataFrame,
    daily_cap_df: pd.DataFrame,
    issue_time_col: str = "issue_time",
) -> pd.DataFrame:
    """按起报时刻 `issue_time` 所在自然日映射严格因果容量（仅依赖 <= issue_date - 1）。

    防止在当日 d 晚间触发预测次日 d+1 步长时，错误读取到尚未完成的 d 日遥测容量。
    """
    out = rolling_df.copy()
    out["_issue_date"] = pd.to_datetime(out[issue_time_col]).dt.normalize()
    cap_lookup = daily_cap_df[
        ["station_id", "date", "c_eff_channel_a_kw", "p_clip_channel_a_kw", "is_curtailment_regime_causal"]
    ].rename(
        columns={
            "date": "_issue_date",
            "c_eff_channel_a_kw": "c_eff_issue_causal_kw",
            "p_clip_channel_a_kw": "p_clip_issue_causal_kw",
            "is_curtailment_regime_causal": "is_curt_issue_causal",
        }
    )
    out = out.merge(cap_lookup, on=["station_id", "_issue_date"], how="left")
    return out.drop(columns=["_issue_date"])


def build_quality_masks(panel: pd.DataFrame) -> pd.DataFrame:
    """构建三档业务质量掩码：
      - is_valid_eval_all: 全量自然日评估集（仅排除功率或气象缺失）
      - is_valid_eval_net: 净运行评估主口径（保留削顶点检验端到端限功率，排除故障/网关断联/全站停运/异常零日）
      - is_valid_train   : 最严格干净训练集（在净运行基础上再排除主动削顶点与 power_norm > 1.8 极端异常）
    """
    out = panel.copy()
    ssrd_missing = (
        _as_bool_series(out["is_ec_ssrd_missing"], fill=True)
        if "is_ec_ssrd_missing" in out.columns
        else out["ssrd_kt"].isna().astype(bool)
    )
    fault_b = _as_bool_series(out["is_fault_status"], fill=False)
    gw_out_b = _as_bool_series(out["is_rooftop_gateway_outage"], fill=False)
    site_out_b = _as_bool_series(out["is_site_outage"], fill=False)
    abn_zero_b = _as_bool_series(out["is_abnormal_zero_day"], fill=False)
    curt_b = _as_bool_series(out["is_curtailed_point"], fill=False)

    base_non_missing = out["active_power_kw"].notna() & (~ssrd_missing)
    net_healthy = (
        base_non_missing
        & (~fault_b)
        & (~gw_out_b)
        & (~site_out_b)
        & (~abn_zero_b)
    )
    out["is_valid_eval_all"] = base_non_missing.to_numpy(dtype=bool)
    out["is_valid_eval_net"] = net_healthy.to_numpy(dtype=bool)
    out["is_valid_train"] = (
        net_healthy
        & (~curt_b)
        & (out["power_norm"].fillna(0.0) <= 1.8)
    ).to_numpy(dtype=bool)
    return out
