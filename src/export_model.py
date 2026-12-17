# -*- coding: utf-8 -*-
"""一次性模型与初始状态导出脚本（仅在训练/打包前运行，不进运行时 Docker 镜像）。

职责：
1. 将 ``models/registry/model_24h/LGB_rich__ALL.joblib`` 导出为 LightGBM 官方原生文本模型
   ``models/model_24h.txt``，彻底规避 Python 3.12 -> 3.11 跨版本 pickle/sklearn 依赖；
2. 生成精简的 ``models/model_24h_meta.json`` 与仅含锁定 ``U2`` 参数的 ``models/model_4h_u2.json``；
3. 从 ``data/processed/station_daily_capacity.csv`` 严格重放 Channel A 因果状态机，
   验证与离线结果误差 < 1e-9 后，导出截至最新历史日的完整热启动状态快照
   ``models/capacity_state_init.json``；
4. 可选 ``--export-golden``：从 Holdout 盲测期抽取极小黄金验证样例写入
   ``tests/fixtures/holdout_golden_sample.json``，用于推理分支长期锁死训练-推理零漂移。

用法::

    .venv/bin/python -m src.export_model --export-golden
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_KW_PER_STRING = 7.5
DEFAULT_PARKING_PRIOR_KW = 21.0


def _replay_channel_a_states(
    daily_cap_csv: Path,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """从 station_daily_capacity.csv 精确重放 Channel A 因果状态机，返回热启动完整状态字典。"""
    df = pd.read_csv(daily_cap_csv, encoding="utf-8-sig", low_memory=False)
    df["date"] = pd.to_datetime(df["date"])

    stations_cfg = cfg["stations"]
    active_stations = [k for k, v in stations_cfg.items() if v.get("active", True)]
    south1_prior = float(cfg.get("capacity", {}).get("south1_hardware_slope_kw", 20.8))
    upper_ratio = float(cfg.get("evaluation", {}).get("postprocess_upper_ratio", 1.15))

    states: dict[str, Any] = {}
    max_replay_diff_c = 0.0
    max_replay_diff_p = 0.0

    for st in active_stations:
        scfg = stations_cfg[st]
        rated_kw = float(scfg["rated_kw"])
        is_rooftop = scfg["area_group"] == "楼顶"
        unclipped_cap = rated_kw * upper_ratio

        ddf = df[df["station_id"] == st].sort_values("date").reset_index(drop=True)
        if len(ddf) == 0:
            raise ValueError(f"station_daily_capacity.csv 缺少站点 {st} 的历史记录")

        if is_rooftop:
            prior_str = round(rated_kw * 0.72 / DEFAULT_KW_PER_STRING, 1)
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

            for i in range(len(ddf)):
                row = ddf.iloc[i]
                # Step A 验证当日因果输出与离线 CSV 完全一致
                if len(kw_hist_hi) >= 5:
                    kw_str_i = float(np.median(kw_hist_hi))
                elif len(kw_hist_all) >= 1:
                    k_n = len(kw_hist_all)
                    kw_str_i = (k_n * float(np.median(kw_hist_all)) + 2.0 * DEFAULT_KW_PER_STRING) / (k_n + 2.0)
                else:
                    kw_str_i = DEFAULT_KW_PER_STRING
                c_eff_i = float(np.clip(cur_eff * kw_str_i, 1.0, unclipped_cap))
                max_replay_diff_c = max(max_replay_diff_c, abs(c_eff_i - float(row["c_eff_channel_a_kw"])))
                max_replay_diff_p = max(max_replay_diff_p, abs(unclipped_cap - float(row["p_clip_channel_a_kw"])))

                # Step B：用当日 i 观测更新状态供 >= i+1 使用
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
                        if pending_eff is not None and abs(new_eff - pending_eff) < 1.2:
                            cur_seg += 1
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

                    if int(row["n_nc_obs"]) >= 6 and pd.notna(row["c_ac_day_obs"]) and new_eff >= 2.0:
                        k_obs = float(row["c_ac_day_obs"]) / new_eff
                        if 3.0 <= k_obs <= 12.0:
                            kw_hist_all.append(k_obs)
                            if float(row["day_max_elev"]) >= 45.0:
                                kw_hist_hi.append(k_obs)

            # 计算截至最新日结算完后（供次日起使用）的因果容量
            if len(kw_hist_hi) >= 5:
                next_kw_str = float(np.median(kw_hist_hi))
            elif len(kw_hist_all) >= 1:
                k_n = len(kw_hist_all)
                next_kw_str = (k_n * float(np.median(kw_hist_all)) + 2.0 * DEFAULT_KW_PER_STRING) / (k_n + 2.0)
            else:
                next_kw_str = DEFAULT_KW_PER_STRING
            next_c_eff = float(np.clip(cur_eff * next_kw_str, 1.0, unclipped_cap))

            states[st] = {
                "station_id": st,
                "device_id": scfg["device_id"],
                "area_group": scfg["area_group"],
                "inverter_model": scfg["inverter_model"],
                "rated_kw": rated_kw,
                "is_rooftop": True,
                "last_settled_date": str(ddf["date"].max().date()),
                "c_eff_kw": next_c_eff,
                "p_clip_kw": unclipped_cap,
                "is_curtailment_regime": False,
                "topo_segment_id": int(cur_seg),
                "rooftop_state": {
                    "cur_eff": float(cur_eff),
                    "cur_act": float(cur_act),
                    "seg_anchor": float(seg_anchor) if seg_anchor is not None else None,
                    "seg_eff_hist": [float(v) for v in seg_eff_hist],
                    "seg_act_hist": [float(v) for v in seg_act_hist],
                    "pending_eff": float(pending_eff) if pending_eff is not None else None,
                    "pending_act": float(pending_act) if pending_act is not None else None,
                    "kw_hist_hi": [float(v) for v in kw_hist_hi],
                    "kw_hist_all": [float(v) for v in kw_hist_all],
                },
            }
        else:
            prior_c = south1_prior if st == "停车场南-1号光伏" else DEFAULT_PARKING_PRIOR_KW
            min_parking_c_eff = max(1.0, 0.15 * rated_kw)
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

            for i in range(len(ddf)):
                row = ddf.iloc[i]
                if len(seg_c_hi) >= 5:
                    c_eff_raw = float(np.median(seg_c_hi))
                elif len(seg_c_all) >= 1:
                    c_eff_raw = float(np.median(seg_c_all))
                else:
                    c_eff_raw = prior_c
                c_eff_i = float(np.clip(c_eff_raw, min_parking_c_eff, unclipped_cap))

                if not in_curt_state:
                    if len(recent_curt) >= 3 and float(np.mean(recent_curt[-10:])) >= 0.30 and len(recent_clip) >= 1:
                        in_curt_state = True
                else:
                    if len(recent_curt) >= 14 and float(np.mean(recent_curt[-14:])) < 0.05:
                        in_curt_state = False

                if in_curt_state and len(recent_clip) >= 1:
                    if len(recent_clip) >= 4:
                        prev_m = (
                            float(np.median(recent_clip[-14:-3]))
                            if len(recent_clip) >= 5
                            else float(recent_clip[0])
                        )
                        last3_m = float(np.median(recent_clip[-3:]))
                        if abs(last3_m - prev_m) / max(prev_m, 0.5) > 0.35:
                            recent_clip = recent_clip[-3:]
                    p_clip_i = float(np.clip(float(np.median(recent_clip[-14:])), 1.0, unclipped_cap))
                else:
                    p_clip_i = unclipped_cap

                max_replay_diff_c = max(max_replay_diff_c, abs(c_eff_i - float(row["c_eff_channel_a_kw"])))
                max_replay_diff_p = max(max_replay_diff_p, abs(p_clip_i - float(row["p_clip_channel_a_kw"])))

                # Step B
                if int(row["n_mid_obs"]) >= 6:
                    recent_curt.append(1.0 if float(row["curtail_v25_ratio"]) >= 0.10 else 0.0)
                if int(row["n_curt_obs"]) >= 4 and pd.notna(row["p_clip_day_p90"]):
                    recent_clip.append(float(row["p_clip_day_p90"]))

                if in_curt_state:
                    continue

                if int(row["n_nc_obs"]) >= 6 and pd.notna(row["c_ac_day_obs"]) and float(row["curtail_v25_ratio"]) < 0.15:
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

                    sh_thr = 0.07 if hi_sun else 0.12
                    sh_shift = False
                    if len(seg_sh) >= 5 and np.isfinite(sh_val):
                        if abs(sh_val - float(np.median(seg_sh))) > sh_thr:
                            sh_shift = True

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

                    i_shift = False
                    if len(seg_isum) >= 8 and np.isfinite(isum_val) and hi_sun:
                        i_ref = float(np.median(seg_isum))
                        if i_ref > 5.0 and abs(isum_val - i_ref) / i_ref > 0.45:
                            i_shift = True

                    consec_v = consec_v + 1 if v_shift else 0
                    consec_sh = consec_sh + 1 if sh_shift else 0
                    consec_i = consec_i + 1 if i_shift else 0

                    nascent_mppt_jump = (
                        1 <= len(seg_sh) < 5
                        and np.isfinite(sh_val)
                        and abs(sh_val - float(np.median(seg_sh))) > 0.35
                    )

                    if consec_v >= 4 or consec_sh >= 4 or consec_i >= 5 or nascent_mppt_jump:
                        cur_seg += 1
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

            # 计算供次日起使用的因果输出
            if len(seg_c_hi) >= 5:
                next_c_raw = float(np.median(seg_c_hi))
            elif len(seg_c_all) >= 1:
                next_c_raw = float(np.median(seg_c_all))
            else:
                next_c_raw = prior_c
            next_c_eff = float(np.clip(next_c_raw, min_parking_c_eff, unclipped_cap))

            next_in_curt = in_curt_state
            if not next_in_curt:
                if len(recent_curt) >= 3 and float(np.mean(recent_curt[-10:])) >= 0.30 and len(recent_clip) >= 1:
                    next_in_curt = True
            else:
                if len(recent_curt) >= 14 and float(np.mean(recent_curt[-14:])) < 0.05:
                    next_in_curt = False
            if next_in_curt and len(recent_clip) >= 1:
                rc_copy = list(recent_clip)
                if len(rc_copy) >= 4:
                    prev_m = float(np.median(rc_copy[-14:-3])) if len(rc_copy) >= 5 else float(rc_copy[0])
                    last3_m = float(np.median(rc_copy[-3:]))
                    if abs(last3_m - prev_m) / max(prev_m, 0.5) > 0.35:
                        rc_copy = rc_copy[-3:]
                next_p_clip = float(np.clip(float(np.median(rc_copy[-14:])), 1.0, unclipped_cap))
            else:
                next_p_clip = unclipped_cap

            states[st] = {
                "station_id": st,
                "device_id": scfg["device_id"],
                "area_group": scfg["area_group"],
                "inverter_model": scfg["inverter_model"],
                "rated_kw": rated_kw,
                "is_rooftop": False,
                "last_settled_date": str(ddf["date"].max().date()),
                "c_eff_kw": next_c_eff,
                "p_clip_kw": next_p_clip,
                "is_curtailment_regime": bool(next_in_curt),
                "topo_segment_id": int(cur_seg),
                "parking_state": {
                    "in_curt_state": bool(in_curt_state),
                    "seg_c_hi": [float(v) for v in seg_c_hi],
                    "seg_c_all": [float(v) for v in seg_c_all],
                    "seg_v1": [float(v) for v in seg_v1],
                    "seg_v2": [float(v) for v in seg_v2],
                    "seg_sh": [float(v) for v in seg_sh],
                    "seg_isum": [float(v) for v in seg_isum],
                    "recent_curt": [float(v) for v in recent_curt[-30:]],
                    "recent_clip": [float(v) for v in recent_clip[-30:]],
                    "consec_v": int(consec_v),
                    "consec_sh": int(consec_sh),
                    "consec_i": int(consec_i),
                },
            }

    if max_replay_diff_c > 1e-6 or max_replay_diff_p > 1e-6:
        raise AssertionError(
            f"Channel A 状态重放偏差超限: max_diff_c={max_replay_diff_c}, max_diff_p={max_replay_diff_p}"
        )
    print(f"[OK] Channel A 状态机重放验证通过: max|Δc_eff|={max_replay_diff_c:.2e}, max|Δp_clip|={max_replay_diff_p:.2e}")
    return {
        "schema_version": "1.0",
        "source": "station_daily_capacity.csv",
        "stations": states,
    }


def export_models(out_dir: Path, export_golden: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((PROJECT_ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))

    # 1. 导出 24h LightGBM 原生文本模型 (.txt) + 精简元数据
    reg24 = PROJECT_ROOT / "models" / "registry" / "model_24h"
    meta24_raw = json.loads((reg24 / "metadata.json").read_text(encoding="utf-8"))
    lgb_sklearn = joblib.load(reg24 / "LGB_rich__ALL.joblib")
    booster: lgb.Booster = lgb_sklearn.booster_

    txt_path = out_dir / "model_24h.txt"
    booster.save_model(str(txt_path))
    reloaded = lgb.Booster(model_file=str(txt_path))

    # 在真实 Holdout 数据上校验原生 .txt 与 .joblib 零漂移
    import sys

    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from norak_solar.features import add_24h_static_and_context_features

    ds_path = PROJECT_ROOT / "data" / "processed" / "dataset_15min_day1_forecast.csv"
    df_ds = pd.read_csv(ds_path, encoding="utf-8-sig", low_memory=False)
    df_ds["timestamp"] = pd.to_datetime(df_ds["timestamp"])
    df_ds["date"] = pd.to_datetime(df_ds["date"])
    micro_bias = float(cfg.get("weather", {}).get("microclimate_daytime_temp_bias_c", 2.06))
    df_ds = add_24h_static_and_context_features(df_ds, microclimate_bias_c=micro_bias)

    feat_cols = meta24_raw["feature_cols"]
    cat_cats = meta24_raw["cat_categories"]
    holdout_day = df_ds[(df_ds["date"] >= "2026-10-26") & (~df_ds["is_night"]) & df_ds[feat_cols].notna().all(axis=1)].copy()
    X_chk = holdout_day[feat_cols].copy()
    for c, cats in cat_cats.items():
        X_chk[c] = X_chk[c].astype(str).astype(pd.CategoricalDtype(categories=cats))

    p_joblib = np.asarray(lgb_sklearn.predict(X_chk), dtype="float64")
    p_native = np.asarray(reloaded.predict(X_chk), dtype="float64")
    max_diff = float(np.max(np.abs(p_joblib - p_native)))
    assert max_diff < 1e-12, f"LightGBM 原生 .txt 与 .joblib 预测不一致: max_diff={max_diff}"
    print(f"[OK] 导出 {txt_path.name} ({booster.num_trees()} 棵树)，Holdout {len(X_chk)} 行校验 max|Δy_norm|={max_diff:.2e}")

    meta24_out = {
        "model_stage": meta24_raw["model_stage"],
        "arch": meta24_raw["arch"],
        "weather_strategy": meta24_raw["weather_strategy"],
        "train_end": meta24_raw["train_end"],
        "num_trees": int(booster.num_trees()),
        "model_file": "model_24h.txt",
        "feature_cols": feat_cols,
        "categorical_cols": meta24_raw["categorical_cols"],
        "cat_categories": cat_cats,
        "postprocess": meta24_raw["postprocess"],
        "required_online_ec_hres_fields": meta24_raw["required_online_ec_hres_fields"],
    }
    (out_dir / "model_24h_meta.json").write_text(
        json.dumps(meta24_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 2. 导出 4h 锁定 U2 参数（不含 U3 树模型）
    reg4 = PROJECT_ROOT / "models" / "registry" / "model_4h"
    meta4_raw = json.loads((reg4 / "metadata.json").read_text(encoding="utf-8"))
    meta4_out = {
        "model_stage": meta4_raw["model_stage"],
        "selected_mode": "u2",
        "coupling_mode": meta4_raw["coupling_mode"],
        "horizon_steps": int(meta4_raw["horizon_steps"]),
        "train_end": meta4_raw["train_end"],
        "rooftop_reference_stations": meta4_raw["rooftop_reference_stations"],
        "tail_taper_start_h": int(meta4_raw["tail_taper_start_h"]),
        "postprocess": meta4_raw["postprocess"],
        "u2_params": meta4_raw["u2_params"],
    }
    (out_dir / "model_4h_u2.json").write_text(
        json.dumps(meta4_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[OK] 导出 model_4h_u2.json (alpha={meta4_out['u2_params']['alpha']:.6f}, tau={meta4_out['u2_params']['tau_steps']:.4f})")

    # 3. 导出 Channel A 热启动状态快照
    cap_state = _replay_channel_a_states(
        PROJECT_ROOT / "data" / "processed" / "station_daily_capacity.csv",
        cfg,
    )
    (out_dir / "capacity_state_init.json").write_text(
        json.dumps(cap_state, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[OK] 导出 capacity_state_init.json ({len(cap_state['stations'])} 台活跃机)")

    # 4. 可选：导出 Holdout 黄金验证样例（用于在独立推理分支长期验证训练-推理零漂移）
    if export_golden:
        _export_golden_fixture(df_ds, reloaded, meta24_out, meta4_out)


def _export_golden_fixture(
    df_ds: pd.DataFrame,
    booster: lgb.Booster,
    meta24: dict[str, Any],
    meta4: dict[str, Any],
) -> None:
    """从 Holdout 抽取 2026-11-15 黄金样本（含楼顶-1/2/3 与限电南-1，涵盖白天与跨夜），写入 tests/fixtures/。"""
    import sys

    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from norak_solar.evaluation import postprocess_power

    w_path = PROJECT_ROOT / "data" / "external" / "ecmwf_ifs9km_prev_day1_hourly.csv"
    w_df = pd.read_csv(w_path, encoding="utf-8-sig")
    w_df["timestamp"] = pd.to_datetime(w_df["timestamp"])
    w_win = w_df[(w_df["timestamp"] >= "2026-11-14 00:00:00") & (w_df["timestamp"] <= "2026-11-17 06:00:00")].copy()

    weather_hourly = {
        "time": w_win["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S").tolist(),
        "ssrd": [float(v) for v in w_win["ssrd"].fillna(0.0).tolist()],
        "tcc": [float(v) for v in w_win["tcc"].fillna(0.0).tolist()],
        "t2m": [float(v - 273.15) for v in w_win["t2m"].tolist()],  # 模拟内网接口 °C 单位
        "ws10m": [float(v) for v in w_win["ws10m"].tolist()],
    }

    # 选取一个晴朗/多云白天起报时刻 2026-11-15 10:00:00 (obs_time = 09:45:00)
    issue_ts = pd.Timestamp("2026-11-15 10:00:00")
    obs_ts = issue_ts - pd.Timedelta(minutes=15)
    target_grid = pd.date_range(issue_ts, periods=96, freq="15min")
    full_grid = pd.DatetimeIndex([obs_ts]).append(target_grid)

    feat_cols = meta24["feature_cols"]
    cat_cats = meta24["cat_categories"]
    day_deg = float(meta24["postprocess"]["daytime_elevation_deg"])
    up_ratio = float(meta24["postprocess"]["upper_ratio"])

    sample_stations = ["楼顶-1号光伏", "楼顶-2号光伏", "楼顶-3号光伏", "停车场南-1号光伏"]
    station_cases: dict[str, Any] = {}
    roof_resids: list[float] = []

    for st in sample_stations:
        sub = df_ds[(df_ds["station_id"] == st) & (df_ds["timestamp"].isin(full_grid))].sort_values("timestamp").copy()
        assert len(sub) == 97, f"{st} 黄金样例行数应为 97，实际 {len(sub)}"
        obs_row = sub.iloc[0]
        # 按 issue_date 的因果容量（2026-11-15）
        c_eff = float(obs_row["c_eff_channel_a_kw"])
        p_clip = float(obs_row["p_clip_channel_a_kw"])
        rated_kw = float(obs_row["rated_kw"])

        day_m = ~sub["is_night"].to_numpy(dtype=bool)
        yn_all = np.zeros(len(sub), dtype="float64")
        X_day = sub.loc[day_m, feat_cols].copy()
        for c, cats in cat_cats.items():
            X_day[c] = X_day[c].astype(str).astype(pd.CategoricalDtype(categories=cats))
        yn_all[day_m] = np.asarray(booster.predict(X_day), dtype="float64")

        # 24h 96 步（严格使用 issue_date 容量，防跨午夜漂移）
        pred_24h = postprocess_power(
            yn_all[1:],
            np.full(96, c_eff),
            np.full(96, p_clip),
            np.full(96, rated_kw),
            sub["solar_elevation"].iloc[1:].to_numpy(dtype="float64"),
            daytime_elevation_deg=day_deg,
            upper_ratio=up_ratio,
        )

        # obs_time 实时状态
        p_obs = float(obs_row["active_power_kw"]) if pd.notna(obs_row["active_power_kw"]) else None
        is_fault = bool(obs_row["is_fault_status"])
        is_curt = bool(obs_row["is_curtailed_point"])
        pv_max_v = float(obs_row["pv_max_v"]) if pd.notna(obs_row["pv_max_v"]) else None
        obs_valid = (
            p_obs is not None
            and p_obs > 0.05
            and (not bool(obs_row["is_night"]))
            and float(obs_row["solar_elevation"]) >= 5.0
            and float(obs_row["cs_ghi"]) >= 50.0
            and (p_obs / max(c_eff, 1e-6)) <= 1.8
            and (not is_fault)
            and (not is_curt)
        )
        self_resid = (p_obs / c_eff - float(yn_all[0])) if (obs_valid and p_obs is not None) else None
        if st.startswith("楼顶") and self_resid is not None:
            roof_resids.append(self_resid)

        station_cases[st] = {
            "device_id": str(obs_row["device_id"]),
            "rated_kw": rated_kw,
            "c_eff_kw": c_eff,
            "p_clip_kw": p_clip,
            "obs_time": str(obs_ts),
            "obs_active_power_kw": p_obs,
            "obs_pv_max_v": pv_max_v,
            "obs_is_fault": is_fault,
            "obs_is_curtailed": is_curt,
            "obs_valid": obs_valid,
            "y_norm_obs_24h": float(yn_all[0]),
            "self_resid": self_resid,
            "obs_cs_ghi": float(obs_row["cs_ghi"]),
            "target_cs_ghi_16": [float(v) for v in sub["cs_ghi"].iloc[1:17].tolist()],
            "target_elev_16": [float(v) for v in sub["solar_elevation"].iloc[1:17].tolist()],
            "y_norm_24h_96": [float(v) for v in yn_all[1:].tolist()],
            "pred_24h_kw_96": [float(v) for v in pred_24h.tolist()],
        }

    # 计算离线参考 U2 4h 16 步预测
    alpha = float(meta4["u2_params"]["alpha"])
    tau = float(meta4["u2_params"]["tau_steps"])
    taper_start = int(meta4["tail_taper_start_h"])
    roof_med = float(np.median(roof_resids)) if roof_resids else None

    for st, rec in station_cases.items():
        if rec["obs_valid"]:
            e_ref = float(rec["self_resid"])
        elif roof_med is not None:
            e_ref = roof_med
        else:
            e_ref = 0.0

        h = np.arange(1, 17, dtype="float64")
        cs_ratio = np.clip(np.asarray(rec["target_cs_ghi_16"]) / max(rec["obs_cs_ghi"], 50.0), 0.0, 2.0)
        raw_delta = alpha * np.exp(-h / tau) * cs_ratio * e_ref
        span = float(16 + 1 - taper_start)
        prog = np.clip((h - (taper_start - 1)) / span, 0.0, 1.0)
        taper = np.where(h >= taper_start, 0.5 * (1.0 + np.cos(np.pi * prog)), 1.0)
        delta = np.where(np.asarray(rec["target_elev_16"]) > day_deg, raw_delta * taper, 0.0)
        yn_4h = np.asarray(rec["y_norm_24h_96"][:16]) + delta
        pred_4h = postprocess_power(
            yn_4h,
            np.full(16, rec["c_eff_kw"]),
            np.full(16, rec["p_clip_kw"]),
            np.full(16, rec["rated_kw"]),
            np.asarray(rec["target_elev_16"]),
            daytime_elevation_deg=day_deg,
            upper_ratio=up_ratio,
        )
        rec["pred_4h_u2_kw_16"] = [float(v) for v in pred_4h.tolist()]

    fixture_dir = PROJECT_ROOT / "tests" / "fixtures"
    fixture_dir.mkdir(parents=True, exist_ok=True)
    fixture_path = fixture_dir / "holdout_golden_sample.json"
    fixture_path.write_text(
        json.dumps(
            {
                "issue_time": str(issue_ts),
                "obs_time": str(obs_ts),
                "weather_hourly": weather_hourly,
                "rooftop_median_resid": roof_med,
                "stations": station_cases,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[OK] 导出黄金离线验证样例 {fixture_path} (roof_med={roof_med})")


def main() -> None:
    parser = argparse.ArgumentParser(description="导出 LightGBM 原生模型、U2 参数与 Channel A 初始状态")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "models", help="输出目录")
    parser.add_argument("--export-golden", action="store_true", help="同步导出 Holdout 黄金验证样例")
    args = parser.parse_args()
    export_models(args.out_dir, export_golden=args.export_golden)


if __name__ == "__main__":
    main()
