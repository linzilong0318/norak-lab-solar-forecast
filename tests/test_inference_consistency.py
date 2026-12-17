# -*- coding: utf-8 -*-
"""端到端训练-推理零漂移检验（对照从 main 分支导出的 Holdout 黄金样例）。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.capacity_tracker import CapacityTracker, parse_feats_to_records, shanghai_to_ts_ms
from src.inference_24h import Solar24hPredictor
from src.inference_4h import Solar4hU2Predictor

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "holdout_golden_sample.json"


def _load_golden_fixture():
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    wh = data["weather_hourly"]
    df_h = pd.DataFrame(
        {
            "ssrd": wh["ssrd"],
            "tcc": wh["tcc"],
            "t2m": wh["t2m"],
            "ws10m": wh["ws10m"],
        },
        index=pd.to_datetime(wh["time"]),
    )
    df_h.index.name = "timestamp"
    return data, df_h


def test_24h_and_4h_match_main_holdout_golden(tmp_path: Path):
    fixture, df_h = _load_golden_fixture()
    issue_time = pd.Timestamp(fixture["issue_time"])
    obs_time = pd.Timestamp(fixture["obs_time"])

    p24 = Solar24hPredictor()
    p4 = Solar4hU2Predictor(predictor_24h=p24)
    tracker = CapacityTracker(cache_dir=tmp_path)
    rcfg = dict(config.DEFAULT_REMOTE_CONFIG)

    # 按先楼顶 3 机、后南-1 的顺序推理，验证：
    # 1. 24h 96 步与 main 离线输出偏差 < 1e-3 kW；
    # 2. 4h 16 步（含南-1 削顶借力楼顶公告板）与 main 离线输出偏差 < 1e-3 kW；
    # 3. 4h 第 16 步与 24h 第 16 步精确零跳变 (0.000 kW)；
    # 4. 夜间功率精确归零。
    for st_name in ["楼顶-1号光伏", "楼顶-2号光伏", "楼顶-3号光伏", "停车场南-1号光伏"]:
        case = fixture["stations"][st_name]
        st_meta = config.ACTIVE_STATIONS[st_name]
        c_eff = float(case["c_eff_kw"])
        p_clip = float(case["p_clip_kw"])

        # --- 24h 推理 ---
        res24, _ = p24.predict_24h(st_meta, issue_time, obs_time, df_h, c_eff, p_clip)
        assert len(res24.points) == 96
        pred24 = np.array([p.val for p in res24.points], dtype="float64")
        gold24 = np.array(case["pred_24h_kw_96"], dtype="float64")
        max_diff_24 = float(np.max(np.abs(pred24 - gold24)))
        assert max_diff_24 < 1e-3, f"{st_name} 24h 偏差过大: {max_diff_24}"
        assert res24.diagnostics["night_zeros"].split("/")[0] == res24.diagnostics["night_zeros"].split("/")[1]

        # --- 4h 推理 ---
        feat_row = {
            "ts": shanghai_to_ts_ms(obs_time),
            "active_power": case["obs_active_power_kw"],
            "status": "故障" if case["obs_is_fault"] else "并网",
        }
        if case["obs_pv_max_v"] is not None:
            feat_row["pv1_v"] = case["obs_pv_max_v"]
            feat_row["pv2_v"] = case["obs_pv_max_v"]
        parsed = parse_feats_to_records([feat_row], rcfg)
        tracker.append_telemetry(st_meta["device_id"], parsed)

        res4 = p4.predict_4h(st_meta, issue_time, obs_time, df_h, parsed, c_eff, p_clip, tracker, rcfg)
        assert len(res4.points) == 16
        pred4 = np.array([p.val for p in res4.points], dtype="float64")
        gold4 = np.array(case["pred_4h_u2_kw_16"], dtype="float64")
        max_diff_4 = float(np.max(np.abs(pred4 - gold4)))
        assert max_diff_4 < 1e-3, f"{st_name} 4h 偏差过大: {max_diff_4}"

        # 验证 h=16 与 24h 基座第 16 步精确零跳变
        assert abs(pred4[15] - pred24[15]) < 1e-6, f"{st_name} h=16 衔接存在跳变"
        assert res4.diagnostics["delta_h16"] == 0.0

        # 验证南-1 削顶期走了楼顶天空公告板救场
        if st_name == "停车场南-1号光伏" and case["obs_is_curtailed"]:
            assert res4.diagnostics["rt_source"] == "rooftop_fallback"
            assert res4.diagnostics["rooftop_ref_cnt"] == 3


def test_4h_no_signal_falls_back_exact_to_24h(tmp_path: Path):
    fixture, df_h = _load_golden_fixture()
    issue_time = pd.Timestamp(fixture["issue_time"])
    obs_time = pd.Timestamp(fixture["obs_time"])

    p24 = Solar24hPredictor()
    p4 = Solar4hU2Predictor(predictor_24h=p24)
    tracker = CapacityTracker(cache_dir=tmp_path)
    rcfg = dict(config.DEFAULT_REMOTE_CONFIG)

    st_meta = config.ACTIVE_STATIONS["楼顶-1号光伏"]
    case = fixture["stations"]["楼顶-1号光伏"]
    c_eff, p_clip = float(case["c_eff_kw"]), float(case["p_clip_kw"])

    res24, _ = p24.predict_24h(st_meta, issue_time, obs_time, df_h, c_eff, p_clip)
    # 传入无功率值的测点（且楼顶公告板为空）-> 必须 100% 退回 24h 基座
    parsed = parse_feats_to_records([{"ts": shanghai_to_ts_ms(obs_time)}], rcfg)
    res4 = p4.predict_4h(st_meta, issue_time, obs_time, df_h, parsed, c_eff, p_clip, tracker, rcfg)

    assert res4.diagnostics["rt_source"] == "none_fallback_24h"
    pred24_16 = np.array([p.val for p in res24.points[:16]])
    pred4_16 = np.array([p.val for p in res4.points])
    assert np.allclose(pred4_16, pred24_16, atol=1e-9)
