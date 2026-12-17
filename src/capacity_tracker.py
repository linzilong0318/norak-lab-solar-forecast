# -*- coding: utf-8 -*-
"""单设备遥测文件缓存、Channel A 有效容量/削顶状态机与楼顶天空共享缓存模块。

核心机制（通俗称“每日记账本 + 过零点结账”与“楼顶天空公告板”）：
1. **热启动零爬坡**：首次启动从 ``models/capacity_state_init.json`` 继承截至历史最新日的
   完整状态机池；若遇全新设备则按物理常数先验冷启动，满 1 个晴日自动收敛；
2. **日内只读不改（严格因果）**：当日 ``d`` 所有推理只读取 ``<= d - 1`` 结算的
   ``(c_eff_kw, p_clip_kw)``，同时将每次收到的 ``feats`` 测点按 ``ts`` 去重追加至
   ``cache/telemetry/<device_id>/<YYYY-MM-DD>.jsonl``；
3. **跨零点自动结账**：进入次日后，自动读取昨日完整遥测记账本与历史气象归档，严格执行与
   训练侧 100% 一致的 10× 电流修复、``V_25C > 660V`` 限电判别、施密特滞回与 2 日拓扑确认，
   原子更新 ``cache/capacity_state.json`` 并清理超期旧文件；
4. **楼顶天空公告板**：楼顶 3 机有效观测的实时残差写入 ``cache/rooftop_sky_ref.json``，
   供削顶态下的 ``停车场南-1号`` 在 ``/infer/4h`` 借力救场。
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config
from .weather_align import build_aligned_weather_and_astro
from .weather_client import WeatherClient

logger = logging.getLogger(__name__)

_PV_I_PATTERN = re.compile(r"^(?:pv|PV)(\d{1,2})(?:_i|电流\(A\)| 电流\(A\))$")


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def ts_ms_to_shanghai(ts_ms: int) -> pd.Timestamp:
    """将 13 位 Unix 毫秒时间戳转换为无时区后缀的北京时间 Timestamp。"""
    return (
        pd.Timestamp(int(ts_ms), unit="ms", tz="UTC")
        .tz_convert(config.SITE_TIMEZONE)
        .tz_localize(None)
    )


def shanghai_to_ts_ms(ts: pd.Timestamp) -> int:
    """将无时区后缀的北京时间 Timestamp 转换为 13 位 Unix 毫秒时间戳。"""
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize(config.SITE_TIMEZONE)
    else:
        t = t.tz_convert(config.SITE_TIMEZONE)
    return int(round(t.timestamp() * 1000.0))


def _lookup_field(
    rec: Dict[str, Any],
    std_name: str,
    aliases: Tuple[str, ...],
    remote_config: Dict[str, str],
) -> Tuple[Any, Optional[str]]:
    mapped = (remote_config.get(f"telemetry.field_map.{std_name}") or "").strip()
    if mapped and mapped in rec:
        return rec[mapped], mapped
    for k in (std_name, *aliases):
        if k in rec:
            return rec[k], k
    return None, None


def _to_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def parse_feats_to_records(
    feats: List[Dict[str, Any]],
    remote_config: Dict[str, str],
) -> List[Dict[str, Any]]:
    """将请求体 ``feats`` 解析为标准化内部测点记录列表（按 ``ts`` 升序去重）。"""
    power_unit = (remote_config.get("telemetry.power_unit", "kW") or "kW").strip().lower()
    by_ts: Dict[int, Dict[str, Any]] = {}

    for raw in feats:
        ts_val = raw.get("ts")
        if ts_val is None:
            raise ValueError("feats 元素缺少必填毫秒时间戳字段 ts")
        ts_ms = int(ts_val)
        ts_dt = ts_ms_to_shanghai(ts_ms)

        # 有功功率 -> kW
        p_raw, p_key = _lookup_field(
            raw,
            "active_power",
            ("active_power_kw", "有功功率(kW)", "有功功率(W)", "power", "activePower"),
            remote_config,
        )
        p_kw = _to_float(p_raw)
        if p_kw is not None:
            if (p_key and "(W)" in p_key) or (power_unit == "w" and p_key != "active_power_kw"):
                p_kw = p_kw / 1000.0
            p_kw = max(0.0, p_kw)

        # 停车场 2 路 MPPT 电压/电流
        pv1_v, _ = _lookup_field(raw, "pv1_v", ("PV1 电压(V)", "pv1_voltage"), remote_config)
        pv2_v, _ = _lookup_field(raw, "pv2_v", ("PV2 电压(V)", "pv2_voltage"), remote_config)
        pv1_i, _ = _lookup_field(raw, "pv1_i", ("PV1 电流(A)", "PV1电流(A)", "pv1_current"), remote_config)
        pv2_i, _ = _lookup_field(raw, "pv2_i", ("PV2 电流(A)", "PV2电流(A)", "pv2_current"), remote_config)

        # 逆变器运行状态
        st_raw, _ = _lookup_field(raw, "status", ("运行状态", "逆变器状态", "run_status"), remote_config)
        st_str = str(st_raw).strip() if st_raw is not None else ""

        # 楼顶 24 路 PV 组串电流（扫描所有 pv1_i ~ pv24_i / PV*电流(A) 键）
        pv_strings: Dict[str, float] = {}
        for k, v in raw.items():
            m = _PV_I_PATTERN.match(str(k).strip())
            if m:
                idx = int(m.group(1))
                if 1 <= idx <= 24:
                    fv = _to_float(v)
                    if fv is not None:
                        pv_strings[f"pv{idx}_i"] = fv

        # 同步确保 pv1_i / pv2_i 与 pv_strings 一致
        pv1_if = _to_float(pv1_i)
        pv2_if = _to_float(pv2_i)
        if pv1_if is None and "pv1_i" in pv_strings:
            pv1_if = pv_strings["pv1_i"]
        if pv2_if is None and "pv2_i" in pv_strings:
            pv2_if = pv_strings["pv2_i"]

        rec: Dict[str, Any] = {
            "ts": ts_ms,
            "timestamp": ts_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "active_power_kw": p_kw,
            "pv1_v": max(0.0, _to_float(pv1_v)) if _to_float(pv1_v) is not None else None,
            "pv2_v": max(0.0, _to_float(pv2_v)) if _to_float(pv2_v) is not None else None,
            "pv1_i": max(0.0, pv1_if) if pv1_if is not None else None,
            "pv2_i": max(0.0, pv2_if) if pv2_if is not None else None,
            "status": st_str,
        }
        if pv_strings:
            rec["pv_strings"] = pv_strings
        by_ts[ts_ms] = rec

    return [by_ts[k] for k in sorted(by_ts.keys())]


def fix_rooftop_10x_current_bug_day(pv_i: pd.DataFrame) -> Tuple[pd.DataFrame, bool]:
    """严格按单自然日的物理守卫：当日任意组串电流 > 25A 时，全天 24 路统一除以 10。"""
    if pv_i.empty:
        return pv_i, False
    row_max = pv_i.max(axis=1)
    if bool((row_max > config.ROOFTOP_10X_BUG_THRESHOLD_A).any()):
        return pv_i / 10.0, True
    return pv_i, False


def _default_station_state(station_meta: Dict[str, Any]) -> Dict[str, Any]:
    """全新未知设备的纯冷启动物理先验状态（无历史快照时使用）。"""
    st = station_meta["station_id"]
    rated_kw = float(station_meta["rated_kw"])
    is_rooftop = bool(station_meta["is_rooftop"])
    unclipped_cap = rated_kw * config.POSTPROCESS_UPPER_RATIO

    if is_rooftop:
        prior_str = round(rated_kw * 0.72 / config.DEFAULT_KW_PER_STRING, 1)
        c_eff = float(np.clip(prior_str * config.DEFAULT_KW_PER_STRING, 1.0, unclipped_cap))
        return {
            "station_id": st,
            "device_id": station_meta["device_id"],
            "area_group": station_meta["area_group"],
            "inverter_model": station_meta["inverter_model"],
            "rated_kw": rated_kw,
            "is_rooftop": True,
            "last_settled_date": "",
            "c_eff_kw": c_eff,
            "p_clip_kw": unclipped_cap,
            "is_curtailment_regime": False,
            "topo_segment_id": 0,
            "rooftop_state": {
                "cur_eff": float(prior_str),
                "cur_act": float(round(prior_str)),
                "seg_anchor": None,
                "seg_eff_hist": [],
                "seg_act_hist": [],
                "pending_eff": None,
                "pending_act": None,
                "kw_hist_hi": [],
                "kw_hist_all": [],
            },
        }

    prior_c = config.SOUTH1_HARDWARE_SLOPE_KW if st == "停车场南-1号光伏" else config.DEFAULT_PARKING_PRIOR_KW
    min_c = max(1.0, 0.15 * rated_kw)
    return {
        "station_id": st,
        "device_id": station_meta["device_id"],
        "area_group": station_meta["area_group"],
        "inverter_model": station_meta["inverter_model"],
        "rated_kw": rated_kw,
        "is_rooftop": False,
        "last_settled_date": "",
        "c_eff_kw": float(np.clip(prior_c, min_c, unclipped_cap)),
        "p_clip_kw": unclipped_cap,
        "is_curtailment_regime": False,
        "topo_segment_id": 0,
        "parking_state": {
            "in_curt_state": False,
            "seg_c_hi": [],
            "seg_c_all": [],
            "seg_v1": [],
            "seg_v2": [],
            "seg_sh": [],
            "seg_isum": [],
            "recent_curt": [],
            "recent_clip": [],
            "consec_v": 0,
            "consec_sh": 0,
            "consec_i": 0,
        },
    }


def _records_to_daily_df(records: List[Dict[str, Any]]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last").set_index("timestamp")
    return df


def _settle_single_day(
    st_state: Dict[str, Any],
    day_str: str,
    day_records: List[Dict[str, Any]],
    hourly_weather: pd.DataFrame,
) -> bool:
    """用 ``day_str`` 完整自然日的遥测记账本与历史气象结算 Channel A Step B（原地更新 ``st_state``）。"""
    if not day_records or hourly_weather is None or hourly_weather.empty:
        return False

    day_start = pd.Timestamp(day_str).normalize()
    day_end = day_start + pd.Timedelta(hours=23, minutes=45)
    aligned = build_aligned_weather_and_astro(hourly_weather, day_start, day_end)

    raw_df = _records_to_daily_df(day_records)
    if raw_df.empty:
        return False

    st_name = st_state["station_id"]
    rated_kw = float(st_state["rated_kw"])
    is_rooftop = bool(st_state["is_rooftop"])
    unclipped_cap = rated_kw * config.POSTPROCESS_UPPER_RATIO
    day_max_elev = float(aligned["solar_elevation"].max())

    # 状态标记
    st_series = raw_df["status"].fillna("").astype(str).str.strip()
    raw_df["is_fault_raw"] = st_series.isin(config.FAULT_CODES).astype("float32")
    raw_df["is_standby_raw"] = st_series.isin(config.STANDBY_CODES).astype("float32")

    # 楼顶 24 路组串电流（含按日 10× 电流 Bug 修复）
    eff_string_eq = np.nan
    active_string_count = np.nan
    if is_rooftop and "pv_strings" in raw_df.columns:
        pv_dicts = [d if isinstance(d, dict) else {} for d in raw_df["pv_strings"].tolist()]
        pv_i_df = pd.DataFrame(pv_dicts, index=raw_df.index).apply(pd.to_numeric, errors="coerce")
        if not pv_i_df.empty:
            pv_i_df, bug_fixed = fix_rooftop_10x_current_bug_day(pv_i_df)
            if bug_fixed:
                logger.warning("[%s] %s 触发楼顶 10× 电流采集 Bug 自动修复（/10）", st_name, day_str)
            pv_pos = pv_i_df.clip(lower=0.0)
            mid_pv = pv_pos[(pv_pos.index.hour >= 10) & (pv_pos.index.hour <= 13)]
            if len(mid_pv) >= 3:
                p90 = mid_pv.quantile(0.90)
                vals = p90.dropna().to_numpy(dtype="float64")
                if len(vals) >= 3:
                    max_v = float(np.max(vals))
                    act = vals[vals > max(0.8, 0.15 * max_v)]
                    if len(act) >= 3:
                        ref_i = float(np.median(act))
                        if ref_i >= 2.5:
                            active_string_count = float(np.sum(vals > max(0.8, 0.15 * ref_i)))
                            norm_eq = np.clip(vals / ref_i, 0.0, 2.05)
                            eff_string_eq = float(np.sum(np.where(vals > max(0.5, 0.10 * ref_i), norm_eq, 0.0)))

    # 统一左对齐 15 分钟重采样
    for col in ("active_power_kw", "pv1_v", "pv2_v", "pv1_i", "pv2_i"):
        if col not in raw_df.columns:
            raw_df[col] = np.nan
        raw_df[col] = pd.to_numeric(raw_df[col], errors="coerce")
    raw_df["pv_max_v"] = raw_df[["pv1_v", "pv2_v"]].max(axis=1)

    res = raw_df[
        ["active_power_kw", "pv_max_v", "pv1_v", "pv2_v", "pv1_i", "pv2_i", "is_fault_raw", "is_standby_raw"]
    ].resample("15min", label="left", closed="left").mean()
    res["n_raw_samples"] = raw_df["active_power_kw"].resample("15min", label="left", closed="left").count()
    res = res.reindex(aligned.index)
    res["n_raw_samples"] = res["n_raw_samples"].fillna(0).astype(int)

    el = aligned["solar_elevation"]
    t_amb = aligned["t2m_c"].fillna(25.0)
    ssrd_kt = aligned["ssrd_kt"]
    kt_ec = aligned["kt_ec"]
    is_night = el <= config.DAYTIME_ELEVATION_DEG
    is_raw_missing = res["n_raw_samples"] == 0
    is_any_fault = (~is_night) & (res["is_fault_raw"].fillna(0.0) > 0.0)
    is_midday_standby = (el > 15.0) & (res["is_standby_raw"].fillna(0.0) > 0.5)
    is_fault_status = is_any_fault | is_midday_standby

    if not is_rooftop:
        res["pv_max_v_25c"] = res["pv_max_v"] + config.V_TEMP_COEFF_V_PER_C * (t_amb - 25.0)
        res["pv1_v_25c"] = res["pv1_v"] + config.V_TEMP_COEFF_V_PER_C * (t_amb - 25.0)
        res["pv2_v_25c"] = res["pv2_v"] + config.V_TEMP_COEFF_V_PER_C * (t_amb - 25.0)
        is_curt = (~is_night) & (res["pv_max_v_25c"] > config.V_25C_CURTAIL_THRESHOLD_V) & (res["active_power_kw"] > 0.5)
    else:
        res["pv_max_v_25c"] = np.nan
        res["pv1_v_25c"] = np.nan
        res["pv2_v_25c"] = np.nan
        is_curt = pd.Series(False, index=res.index)

    # 异常零发电日检查（晴亮白天 P90 < 1.5% 额定）
    midday_bright_zero = (~is_night) & (el > 10.0) & (ssrd_kt > 120.0)
    n_bz = int(midday_bright_zero.sum())
    bz_p = res.loc[midday_bright_zero, "active_power_kw"].dropna()
    is_abn_zero = (n_bz >= 8) and (len(bz_p) >= 1) and (float(bz_p.quantile(0.90)) < 0.015 * rated_kw)

    mid_bright = (
        (~is_night)
        & (el >= 25.0)
        & (ssrd_kt >= 350.0)
        & (kt_ec >= 0.55)
        & (~is_raw_missing)
        & (~is_fault_status)
        & (not is_abn_zero)
        & (res["active_power_kw"] > 0.5)
    )
    nc = res.loc[mid_bright & (~is_curt)].copy()
    n_nc_obs = len(nc)
    c_ac_day_obs = np.nan
    i1_norm_day = i2_norm_day = i1_share_day = pv1_v25_day = pv2_v25_day = np.nan
    if n_nc_obs > 0:
        ssrd_nc = ssrd_kt.reindex(nc.index) / 1000.0
        c_ac_day_obs = float((nc["active_power_kw"] / ssrd_nc).median())
        if not is_rooftop:
            if nc["pv1_i"].notna().any():
                i1_norm_day = float((nc["pv1_i"] / ssrd_nc).median())
            if nc["pv2_i"].notna().any():
                i2_norm_day = float((nc["pv2_i"] / ssrd_nc).median())
            isum_nc = nc["pv1_i"] + nc["pv2_i"]
            sh_nc = np.where(isum_nc > 1.0, nc["pv1_i"] / isum_nc, np.nan)
            if np.isfinite(sh_nc).any():
                i1_share_day = float(np.nanmedian(sh_nc))
            if nc["pv1_v_25c"].notna().any():
                pv1_v25_day = float(nc["pv1_v_25c"].median())
            if nc["pv2_v_25c"].notna().any():
                pv2_v25_day = float(nc["pv2_v_25c"].median())

    mid_obs_all = (~is_night) & (el > 15.0) & (~is_raw_missing) & (res["active_power_kw"] > 0.5)
    n_mid_obs = int(mid_obs_all.sum())
    curtail_v25_ratio = float(is_curt.loc[mid_obs_all].mean()) if n_mid_obs > 0 else 0.0
    curt_vals = res.loc[mid_obs_all & is_curt, "active_power_kw"].dropna()
    n_curt_obs = len(curt_vals)
    p_clip_day_p90 = float(curt_vals.quantile(0.90)) if n_curt_obs > 0 else np.nan

    # 执行与 capacity.py 100% 一致的 Step B 状态机更新
    if is_rooftop:
        rs = st_state["rooftop_state"]
        cur_eff = float(rs["cur_eff"])
        cur_act = float(rs["cur_act"])
        seg_anchor = rs["seg_anchor"]
        seg_eff_hist = list(rs["seg_eff_hist"])
        seg_act_hist = list(rs["seg_act_hist"])
        pending_eff = rs["pending_eff"]
        pending_act = rs["pending_act"]
        kw_hist_hi = list(rs["kw_hist_hi"])
        kw_hist_all = list(rs["kw_hist_all"])
        cur_seg = int(st_state["topo_segment_id"])

        if np.isfinite(eff_string_eq) and eff_string_eq >= 1.0:
            new_eff = float(eff_string_eq)
            new_act = float(active_string_count) if np.isfinite(active_string_count) else np.nan
            if seg_anchor is None:
                seg_eff_hist = [new_eff]
                seg_anchor = new_eff
                cur_eff = new_eff
                if np.isfinite(new_act):
                    seg_act_hist = [new_act]
                    cur_act = new_act
            elif abs(new_eff - float(seg_anchor)) >= 0.8:
                if pending_eff is not None and abs(new_eff - float(pending_eff)) < 1.2:
                    cur_seg += 1
                    seg_eff_hist = [float(pending_eff), new_eff]
                    seg_anchor = float(np.median(seg_eff_hist))
                    cur_eff = seg_anchor
                    if pending_act is not None and np.isfinite(new_act):
                        seg_act_hist = [float(pending_act), new_act]
                        cur_act = float(np.median(seg_act_hist))
                    elif np.isfinite(new_act):
                        seg_act_hist = [new_act]
                        cur_act = new_act
                    pending_eff = None
                    pending_act = None
                    logger.info(
                        "[%s] %s 确认楼顶组串拓扑变更 -> seg=%d, eff_string_eq=%.2f",
                        st_name,
                        day_str,
                        cur_seg,
                        cur_eff,
                    )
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

            if n_nc_obs >= 6 and np.isfinite(c_ac_day_obs) and new_eff >= 2.0:
                k_obs = float(c_ac_day_obs) / new_eff
                if 3.0 <= k_obs <= 12.0:
                    kw_hist_all.append(k_obs)
                    if day_max_elev >= 45.0:
                        kw_hist_hi.append(k_obs)

        if len(kw_hist_hi) >= 5:
            kw_str = float(np.median(kw_hist_hi))
        elif len(kw_hist_all) >= 1:
            k_n = len(kw_hist_all)
            kw_str = (k_n * float(np.median(kw_hist_all)) + 2.0 * config.DEFAULT_KW_PER_STRING) / (k_n + 2.0)
        else:
            kw_str = config.DEFAULT_KW_PER_STRING

        st_state["topo_segment_id"] = cur_seg
        st_state["c_eff_kw"] = float(np.clip(cur_eff * kw_str, 1.0, unclipped_cap))
        st_state["p_clip_kw"] = unclipped_cap
        st_state["is_curtailment_regime"] = False
        st_state["last_settled_date"] = day_str
        st_state["rooftop_state"] = {
            "cur_eff": cur_eff,
            "cur_act": cur_act,
            "seg_anchor": seg_anchor,
            "seg_eff_hist": seg_eff_hist[-120:],
            "seg_act_hist": seg_act_hist[-120:],
            "pending_eff": pending_eff,
            "pending_act": pending_act,
            "kw_hist_hi": kw_hist_hi[-200:],
            "kw_hist_all": kw_hist_all[-200:],
        }
        return True

    # === 停车场 4 机 ===
    ps = st_state["parking_state"]
    prior_c = config.SOUTH1_HARDWARE_SLOPE_KW if st_name == "停车场南-1号光伏" else config.DEFAULT_PARKING_PRIOR_KW
    min_c = max(1.0, 0.15 * rated_kw)
    in_curt_state = bool(ps["in_curt_state"])
    seg_c_hi = list(ps["seg_c_hi"])
    seg_c_all = list(ps["seg_c_all"])
    seg_v1 = list(ps["seg_v1"])
    seg_v2 = list(ps["seg_v2"])
    seg_sh = list(ps["seg_sh"])
    seg_isum = list(ps["seg_isum"])
    recent_curt = list(ps["recent_curt"])
    recent_clip = list(ps["recent_clip"])
    consec_v = int(ps["consec_v"])
    consec_sh = int(ps["consec_sh"])
    consec_i = int(ps["consec_i"])
    cur_seg = int(st_state["topo_segment_id"])

    # 先按截至昨日的历史推进施密特滞回状态（与 capacity.py Step A->B 顺序对齐）
    if not in_curt_state:
        if len(recent_curt) >= 3 and float(np.mean(recent_curt[-10:])) >= 0.30 and len(recent_clip) >= 1:
            in_curt_state = True
    else:
        if len(recent_curt) >= 14 and float(np.mean(recent_curt[-14:])) < 0.05:
            in_curt_state = False

    if n_mid_obs >= 6:
        recent_curt.append(1.0 if curtail_v25_ratio >= 0.10 else 0.0)
    if n_curt_obs >= 4 and np.isfinite(p_clip_day_p90):
        recent_clip.append(float(p_clip_day_p90))

    if (not in_curt_state) and n_nc_obs >= 6 and np.isfinite(c_ac_day_obs) and curtail_v25_ratio < 0.15:
        c_val = float(c_ac_day_obs)
        isum_val = (i1_norm_day + i2_norm_day) if (np.isfinite(i1_norm_day) and np.isfinite(i2_norm_day)) else np.nan
        hi_sun = bool(day_max_elev >= 45.0)

        sh_thr = 0.07 if hi_sun else 0.12
        sh_shift = len(seg_sh) >= 5 and np.isfinite(i1_share_day) and abs(i1_share_day - float(np.median(seg_sh))) > sh_thr

        v_shift = False
        if len(seg_v1) >= 5 and np.isfinite(pv1_v25_day) and np.isfinite(pv2_v25_day):
            v1_ref = float(np.median(seg_v1))
            v2_ref = float(np.median(seg_v2))
            rel_v1 = abs(pv1_v25_day - v1_ref) / v1_ref if v1_ref > 100 else 0.0
            rel_v2 = abs(pv2_v25_day - v2_ref) / v2_ref if v2_ref > 100 else 0.0
            if hi_sun and (rel_v1 > 0.22 or rel_v2 > 0.22):
                v_shift = True
            elif (not hi_sun) and (rel_v1 > 0.38 or rel_v2 > 0.38) and sh_shift:
                v_shift = True

        i_shift = False
        if len(seg_isum) >= 8 and np.isfinite(isum_val) and hi_sun:
            i_ref = float(np.median(seg_isum))
            if i_ref > 5.0 and abs(isum_val - i_ref) / i_ref > 0.45:
                i_shift = True

        consec_v = consec_v + 1 if v_shift else 0
        consec_sh = consec_sh + 1 if sh_shift else 0
        consec_i = consec_i + 1 if i_shift else 0

        nascent_jump = (
            1 <= len(seg_sh) < 5
            and np.isfinite(i1_share_day)
            and abs(i1_share_day - float(np.median(seg_sh))) > 0.35
        )
        if consec_v >= 4 or consec_sh >= 4 or consec_i >= 5 or nascent_jump:
            cur_seg += 1
            seg_c_all = [c_val]
            seg_c_hi = [c_val] if hi_sun else []
            seg_v1 = [pv1_v25_day] if np.isfinite(pv1_v25_day) else []
            seg_v2 = [pv2_v25_day] if np.isfinite(pv2_v25_day) else []
            seg_sh = [i1_share_day] if np.isfinite(i1_share_day) else []
            seg_isum = [isum_val] if (np.isfinite(isum_val) and hi_sun) else []
            consec_v = consec_sh = consec_i = 0
            logger.info("[%s] %s 确认停车场拓扑变更 -> seg=%d, c_obs=%.2fkW", st_name, day_str, cur_seg, c_val)
        else:
            seg_c_all.append(c_val)
            if hi_sun:
                seg_c_hi.append(c_val)
                if np.isfinite(isum_val):
                    seg_isum.append(isum_val)
                if np.isfinite(pv1_v25_day):
                    seg_v1.append(pv1_v25_day)
                if np.isfinite(pv2_v25_day):
                    seg_v2.append(pv2_v25_day)
            elif len(seg_v1) < 5:
                if np.isfinite(pv1_v25_day):
                    seg_v1.append(pv1_v25_day)
                if np.isfinite(pv2_v25_day):
                    seg_v2.append(pv2_v25_day)
            if np.isfinite(i1_share_day):
                seg_sh.append(i1_share_day)

    # 计算次日因果输出
    if len(seg_c_hi) >= 5:
        next_c_raw = float(np.median(seg_c_hi))
    elif len(seg_c_all) >= 1:
        next_c_raw = float(np.median(seg_c_all))
    else:
        next_c_raw = prior_c
    next_c_eff = float(np.clip(next_c_raw, min_c, unclipped_cap))

    next_in_curt = in_curt_state
    if not next_in_curt:
        if len(recent_curt) >= 3 and float(np.mean(recent_curt[-10:])) >= 0.30 and len(recent_clip) >= 1:
            next_in_curt = True
    else:
        if len(recent_curt) >= 14 and float(np.mean(recent_curt[-14:])) < 0.05:
            next_in_curt = False

    if next_in_curt and len(recent_clip) >= 1:
        if len(recent_clip) >= 4:
            prev_m = float(np.median(recent_clip[-14:-3])) if len(recent_clip) >= 5 else float(recent_clip[0])
            last3_m = float(np.median(recent_clip[-3:]))
            if abs(last3_m - prev_m) / max(prev_m, 0.5) > 0.35:
                recent_clip = recent_clip[-3:]
        next_p_clip = float(np.clip(float(np.median(recent_clip[-14:])), 1.0, unclipped_cap))
    else:
        next_p_clip = unclipped_cap

    st_state["topo_segment_id"] = cur_seg
    st_state["c_eff_kw"] = next_c_eff
    st_state["p_clip_kw"] = next_p_clip
    st_state["is_curtailment_regime"] = bool(next_in_curt)
    st_state["last_settled_date"] = day_str
    st_state["parking_state"] = {
        "in_curt_state": bool(in_curt_state),
        "seg_c_hi": seg_c_hi[-200:],
        "seg_c_all": seg_c_all[-200:],
        "seg_v1": seg_v1[-120:],
        "seg_v2": seg_v2[-120:],
        "seg_sh": seg_sh[-120:],
        "seg_isum": seg_isum[-120:],
        "recent_curt": recent_curt[-30:],
        "recent_clip": recent_clip[-30:],
        "consec_v": consec_v,
        "consec_sh": consec_sh,
        "consec_i": consec_i,
    }
    return True


class CapacityTracker:
    """管理单机遥测记账本、Channel A 状态档案与楼顶天空公告板。"""

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        init_state_path: Optional[Path] = None,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else config.CACHE_DIR
        self.init_state_path = Path(init_state_path) if init_state_path is not None else config.CAPACITY_STATE_INIT
        self._lock = threading.Lock()
        self._ensure_state_file()

    @property
    def state_file(self) -> Path:
        return self.cache_dir / "capacity_state.json"

    @property
    def telemetry_root(self) -> Path:
        return self.cache_dir / "telemetry"

    @property
    def rooftop_ref_file(self) -> Path:
        return self.cache_dir / "rooftop_sky_ref.json"

    def _ensure_state_file(self) -> None:
        with self._lock:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            if not self.state_file.exists():
                if self.init_state_path.exists():
                    init_data = json.loads(self.init_state_path.read_text(encoding="utf-8"))
                    _atomic_write_json(self.state_file, init_data)
                    logger.info("Channel A 容量状态已从冷启动快照热继承：%s", self.init_state_path)
                else:
                    blank = {
                        "schema_version": "1.0",
                        "source": "cold_start_prior",
                        "stations": {
                            st: _default_station_state(meta)
                            for st, meta in config.ACTIVE_STATIONS.items()
                        },
                    }
                    _atomic_write_json(self.state_file, blank)
                    logger.warning("未找到初始容量快照，已按物理先验冷启动")

    def _load_all_states(self) -> Dict[str, Any]:
        if not self.state_file.exists():
            self._ensure_state_file()
        return json.loads(self.state_file.read_text(encoding="utf-8"))

    def get_summary_status(self) -> Dict[str, Any]:
        with self._lock:
            data = self._load_all_states()
            dates = [
                v.get("last_settled_date", "")
                for v in data.get("stations", {}).values()
                if v.get("last_settled_date")
            ]
            return {
                "stations_tracked": len(data.get("stations", {})),
                "latest_settled_date": max(dates) if dates else "",
            }

    # ------------------------------------------------------------------
    # 1. 每日遥测记账本（按设备 + 自然日存储，ts 去重）
    # ------------------------------------------------------------------
    def append_telemetry(
        self,
        device_id: str,
        records: List[Dict[str, Any]],
        retention_days: int = 14,
    ) -> None:
        if not records:
            return
        with self._lock:
            dev_dir = self.telemetry_root / str(device_id)
            dev_dir.mkdir(parents=True, exist_ok=True)

            by_day: Dict[str, List[Dict[str, Any]]] = {}
            for r in records:
                day_str = str(r["timestamp"])[:10]
                by_day.setdefault(day_str, []).append(r)

            latest_day = max(by_day.keys())
            for day_str, day_recs in by_day.items():
                fp = dev_dir / f"{day_str}.jsonl"
                merged: Dict[int, Dict[str, Any]] = {}
                if fp.exists():
                    for line in fp.read_text(encoding="utf-8").splitlines():
                        if not line.strip():
                            continue
                        try:
                            old = json.loads(line)
                            merged[int(old["ts"])] = old
                        except Exception:
                            continue
                for r in day_recs:
                    merged[int(r["ts"])] = r
                ordered = [merged[k] for k in sorted(merged.keys())]
                content = "\n".join(json.dumps(x, ensure_ascii=False) for x in ordered) + "\n"
                _atomic_write_text(fp, content)

            # 清理超期旧记账本
            if retention_days > 0:
                cutoff = (pd.Timestamp(latest_day).normalize() - pd.Timedelta(days=retention_days)).date()
                for fp in dev_dir.glob("*.jsonl"):
                    try:
                        if pd.Timestamp(fp.stem).date() < cutoff:
                            fp.unlink(missing_ok=True)
                    except Exception:
                        pass

    def load_day_telemetry(self, device_id: str, day_str: str) -> List[Dict[str, Any]]:
        fp = self.telemetry_root / str(device_id) / f"{day_str}.jsonl"
        if not fp.exists():
            return []
        out: List[Dict[str, Any]] = []
        for line in fp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except Exception:
                    continue
        return out

    # ------------------------------------------------------------------
    # 2. 跨零点自动结账并获取严格因果容量 (<= issue_date - 1)
    # ------------------------------------------------------------------
    def get_causal_capacity(
        self,
        station_meta: Dict[str, Any],
        issue_time: pd.Timestamp,
        weather_client: Optional[WeatherClient],
        remote_config: Dict[str, str],
    ) -> Tuple[float, float, Dict[str, Any]]:
        """返回严格因果（``<= issue_date - 1``）的 ``(c_eff_kw, p_clip_kw, diag)``。"""
        st_name = station_meta["station_id"]
        dev_id = station_meta["device_id"]
        issue_date = issue_time.normalize()
        yesterday = (issue_date - pd.Timedelta(days=1)).normalize()

        with self._lock:
            all_data = self._load_all_states()
            st_map = all_data.setdefault("stations", {})
            if st_name not in st_map:
                st_map[st_name] = _default_station_state(station_meta)
            st_state = st_map[st_name]

            # 仅检查存在遥测缓存文件的已完结自然日 (last_settled_date < d <= yesterday)
            last_str = st_state.get("last_settled_date") or ""
            dev_dir = self.telemetry_root / str(dev_id)
            settled_any = False
            if dev_dir.exists() and weather_client is not None:
                cand_days = sorted(
                    fp.stem
                    for fp in dev_dir.glob("*.jsonl")
                    if (not last_str or fp.stem > last_str) and pd.Timestamp(fp.stem).normalize() <= yesterday
                )
                for day_str in cand_days:
                    day_recs = self.load_day_telemetry(dev_id, day_str)
                    day_weather = weather_client.load_archived_day_hourly(day_str)
                    if day_recs and day_weather is not None:
                        if _settle_single_day(st_state, day_str, day_recs, day_weather):
                            settled_any = True
                            logger.info(
                                "[%s] Channel A 完成 %s 日度结算：c_eff=%.2fkW p_clip=%.2fkW curt=%s seg=%d",
                                st_name,
                                day_str,
                                st_state["c_eff_kw"],
                                st_state["p_clip_kw"],
                                st_state["is_curtailment_regime"],
                                st_state["topo_segment_id"],
                            )
            if settled_any:
                _atomic_write_json(self.state_file, all_data)

            c_eff = float(st_state["c_eff_kw"])
            p_clip = float(st_state["p_clip_kw"])
            diag = {
                "last_settled_date": st_state.get("last_settled_date", ""),
                "is_curtailment_regime": bool(st_state.get("is_curtailment_regime", False)),
                "topo_segment_id": int(st_state.get("topo_segment_id", 0)),
                "override_applied": False,
            }

        # Nacos 应急人工覆盖（可选，最高优先级）
        for key_id in (dev_id, st_name):
            ov_c = remote_config.get(f"capacity.override.{key_id}.c_eff_kw")
            ov_p = remote_config.get(f"capacity.override.{key_id}.p_clip_kw")
            if ov_c:
                c_eff = float(ov_c)
                diag["override_applied"] = True
            if ov_p:
                p_clip = float(ov_p)
                diag["override_applied"] = True

        return c_eff, p_clip, diag

    # ------------------------------------------------------------------
    # 3. 提取 obs_time 15min 左对齐窗口内的瞬时遥测状态（供 4h U2 使用）
    # ------------------------------------------------------------------
    def extract_obs_slot_telemetry(
        self,
        station_meta: Dict[str, Any],
        current_records: List[Dict[str, Any]],
        obs_time: pd.Timestamp,
        t2m_c_obs: float,
        solar_elev_obs: float,
    ) -> Dict[str, Any]:
        """聚合 ``[obs_time, obs_time + 15min)`` 内的实时遥测均值与瞬时故障/削顶标志。"""
        obs_start_ms = shanghai_to_ts_ms(obs_time)
        obs_end_ms = shanghai_to_ts_ms(obs_time + pd.Timedelta(minutes=config.STEP_MINUTES))

        # 合并当日缓存与本次请求测点，防止单次请求只传了部分采样点
        day_str = str(obs_time.date())
        cached_day = self.load_day_telemetry(station_meta["device_id"], day_str)
        merged: Dict[int, Dict[str, Any]] = {int(r["ts"]): r for r in cached_day}
        for r in current_records:
            merged[int(r["ts"])] = r

        slot_recs = [r for ts_k, r in merged.items() if obs_start_ms <= ts_k < obs_end_ms]
        if not slot_recs:
            return {
                "n_samples": 0,
                "active_power_kw": None,
                "pv_max_v_25c": None,
                "is_fault_status": False,
                "is_curtailed_point": False,
            }

        p_vals = [float(r["active_power_kw"]) for r in slot_recs if r.get("active_power_kw") is not None]
        active_power_kw = float(np.mean(p_vals)) if p_vals else None

        fault_flags = [1.0 if str(r.get("status", "")).strip() in config.FAULT_CODES else 0.0 for r in slot_recs]
        standby_flags = [1.0 if str(r.get("status", "")).strip() in config.STANDBY_CODES else 0.0 for r in slot_recs]
        is_night = solar_elev_obs <= config.DAYTIME_ELEVATION_DEG
        is_fault = (not is_night) and (float(np.mean(fault_flags)) > 0.0)
        is_standby = (solar_elev_obs > 15.0) and (float(np.mean(standby_flags)) > 0.5)
        is_fault_status = bool(is_fault or is_standby)

        pv_max_v_25c = None
        is_curtailed = False
        if not station_meta["is_rooftop"]:
            vmax_list = []
            for r in slot_recs:
                v_cands = [float(r[c]) for c in ("pv1_v", "pv2_v") if r.get(c) is not None]
                if v_cands:
                    vmax_list.append(max(v_cands))
            if vmax_list:
                t_val = float(t2m_c_obs) if np.isfinite(t2m_c_obs) else 25.0
                pv_max_v_25c = float(np.mean(vmax_list)) + config.V_TEMP_COEFF_V_PER_C * (t_val - 25.0)
                if (
                    (not is_night)
                    and pv_max_v_25c > config.V_25C_CURTAIL_THRESHOLD_V
                    and active_power_kw is not None
                    and active_power_kw > 0.5
                ):
                    is_curtailed = True

        return {
            "n_samples": len(slot_recs),
            "active_power_kw": active_power_kw,
            "pv_max_v_25c": pv_max_v_25c,
            "is_fault_status": is_fault_status,
            "is_curtailed_point": is_curtailed,
        }

    # ------------------------------------------------------------------
    # 4. 楼顶天空公告板（cache/rooftop_sky_ref.json）
    # ------------------------------------------------------------------
    def update_rooftop_sky_ref(
        self,
        obs_time: pd.Timestamp,
        station_id: str,
        self_resid: Optional[float],
        obs_valid: bool,
        retention_hours: int = 4,
    ) -> None:
        if station_id not in config.ROOFTOP_REFERENCE_STATIONS:
            return
        slot_key = obs_time.strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            board: Dict[str, Dict[str, Any]] = {}
            if self.rooftop_ref_file.exists():
                try:
                    board = json.loads(self.rooftop_ref_file.read_text(encoding="utf-8"))
                except Exception:
                    board = {}
            slot_entry = board.setdefault(slot_key, {})
            if obs_valid and self_resid is not None and np.isfinite(self_resid):
                slot_entry[station_id] = float(self_resid)
            else:
                slot_entry.pop(station_id, None)

            # 清理超过保留小时数的历史槽位
            cutoff = obs_time - pd.Timedelta(hours=retention_hours)
            cleaned = {
                k: v
                for k, v in board.items()
                if v and pd.Timestamp(k) >= cutoff
            }
            _atomic_write_json(self.rooftop_ref_file, cleaned)

    def get_rooftop_sky_ref(self, obs_time: pd.Timestamp) -> Tuple[Optional[float], int]:
        slot_key = obs_time.strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            if not self.rooftop_ref_file.exists():
                return None, 0
            try:
                board = json.loads(self.rooftop_ref_file.read_text(encoding="utf-8"))
            except Exception:
                return None, 0
            slot_entry = board.get(slot_key) or {}
            vals = [float(v) for v in slot_entry.values() if v is not None and np.isfinite(float(v))]
            if not vals:
                return None, 0
            return float(np.median(vals)), len(vals)
