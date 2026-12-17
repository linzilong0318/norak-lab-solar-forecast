# -*- coding: utf-8 -*-
"""Channel A 热启动、遥测记账本、10× 电流修复、V_25C 限电判别、过零点因果结算与楼顶公告板测试。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.capacity_tracker import (
    CapacityTracker,
    fix_rooftop_10x_current_bug_day,
    parse_feats_to_records,
    shanghai_to_ts_ms,
)
from src.weather_client import WeatherClient


def _make_clear_day_weather(day_str: str) -> pd.DataFrame:
    start = pd.Timestamp(day_str) - pd.Timedelta(hours=6)
    idx = pd.date_range(start, periods=36, freq="h")
    hrs = idx.hour.to_numpy()
    ssrd = np.where((hrs >= 7) & (hrs <= 17), 750.0 * np.sin(np.pi * (hrs - 6) / 12.0), 0.0)
    return pd.DataFrame(
        {
            "ssrd": np.clip(ssrd, 0.0, None),
            "tcc": np.full(len(idx), 0.05),
            "t2m": np.full(len(idx), 25.0),
            "ws10m": np.full(len(idx), 2.0),
        },
        index=idx,
    )


def test_warm_start_from_init_snapshot(tmp_path: Path):
    tracker = CapacityTracker(cache_dir=tmp_path)
    rcfg = dict(config.DEFAULT_REMOTE_CONFIG)
    issue = pd.Timestamp("2026-12-01 10:00:00")

    # 校验南-1 限电状态与楼顶-3 增容状态均热继承成功
    s1_meta = config.ACTIVE_STATIONS["停车场南-1号光伏"]
    c1, p1, d1 = tracker.get_causal_capacity(s1_meta, issue, None, rcfg)
    assert 20.0 < c1 < 25.0
    assert 8.0 < p1 < 12.0
    assert d1["is_curtailment_regime"] is True

    r3_meta = config.ACTIVE_STATIONS["楼顶-3号光伏"]
    c3, p3, d3 = tracker.get_causal_capacity(r3_meta, issue, None, rcfg)
    assert 95.0 < c3 < 106.0
    assert np.isclose(p3, 172.5)
    assert d3["is_curtailment_regime"] is False


def test_rooftop_10x_bug_fix_and_2day_topology_reset(tmp_path: Path):
    # 1. 验证 10x 电流 Bug 修复
    idx = pd.date_range("2026-12-02 10:00:00", periods=10, freq="15min")
    pv_bug = pd.DataFrame({f"pv{i}_i": np.full(10, 80.0) for i in range(1, 15)}, index=idx)
    fixed, triggered = fix_rooftop_10x_current_bug_day(pv_bug)
    assert triggered is True
    assert np.isclose(float(fixed.max().max()), 8.0)

    # 2. 验证楼顶-1 号从 ~9.4 串阶跃增容到 14 串：第 1 天不切、第 2 天确认切换（且当日严格因果不改）
    tracker = CapacityTracker(cache_dir=tmp_path)
    w_client = WeatherClient(cache_dir=tmp_path)
    r1_meta = config.ACTIVE_STATIONS["楼顶-1号光伏"]
    rcfg = dict(config.DEFAULT_REMOTE_CONFIG)

    c_before, _, d_before = tracker.get_causal_capacity(
        r1_meta, pd.Timestamp("2026-12-01 10:00:00"), w_client, rcfg
    )
    seg_before = d_before["topo_segment_id"]

    # 构造 12-01 与 12-02 两天 14 路满流（8A，同时在 12-01 故意制造 10x Bug 80A 测试修复）
    for day_str, curr_a in [("2026-12-01", 80.0), ("2026-12-02", 8.0)]:
        w_client.archive_hourly_dataframe(_make_clear_day_weather(day_str))
        ts_grid = pd.date_range(f"{day_str} 10:00:00", f"{day_str} 13:45:00", freq="15min")
        feats = []
        for ts in ts_grid:
            row = {"ts": shanghai_to_ts_ms(ts), "active_power": 72.0, "status": "并网"}
            for s in range(1, 15):
                row[f"pv{s}_i"] = curr_a
            for s in range(15, 25):
                row[f"pv{s}_i"] = 0.0
            feats.append(row)
        recs = parse_feats_to_records(feats, rcfg)
        tracker.append_telemetry(r1_meta["device_id"], recs)

    # 12-02 当天：仅结算了 12-01（第 1 个新档位日，置为 pending，容量尚不突变）
    c_day2, _, d_day2 = tracker.get_causal_capacity(
        r1_meta, pd.Timestamp("2026-12-02 10:00:00"), w_client, rcfg
    )
    assert d_day2["last_settled_date"] == "2026-12-01"
    assert d_day2["topo_segment_id"] == seg_before
    assert np.isclose(c_day2, c_before)

    # 12-03 当天：结算完 12-02（连续 2 日确认 14 串），触发拓扑重置，容量跃升至 ~100+ kW
    c_day3, _, d_day3 = tracker.get_causal_capacity(
        r1_meta, pd.Timestamp("2026-12-03 10:00:00"), w_client, rcfg
    )
    assert d_day3["last_settled_date"] == "2026-12-02"
    assert d_day3["topo_segment_id"] == seg_before + 1
    assert c_day3 > c_before + 20.0


def test_parking_v25c_curtailment_and_rooftop_sky_board(tmp_path: Path):
    tracker = CapacityTracker(cache_dir=tmp_path)
    s1_meta = config.ACTIVE_STATIONS["停车场南-1号光伏"]
    rcfg = dict(config.DEFAULT_REMOTE_CONFIG)

    obs_time = pd.Timestamp("2026-12-01 12:00:00")
    feats = [
        {
            "ts": shanghai_to_ts_ms(obs_time + pd.Timedelta(minutes=3)),
            "active_power": 10.1,
            "pv1_v": 675.0,  # T=25C 时 V_25C = 675 > 660V -> 触发瞬时削顶
            "pv2_v": 670.0,
            "pv1_i": 8.0,
            "pv2_i": 8.0,
            "status": "并网",
        }
    ]
    recs = parse_feats_to_records(feats, rcfg)
    tel = tracker.extract_obs_slot_telemetry(s1_meta, recs, obs_time, t2m_c_obs=25.0, solar_elev_obs=35.0)
    assert tel["is_curtailed_point"] is True
    assert tel["pv_max_v_25c"] > 660.0

    # 楼顶天空公告板写入与中位数读取
    tracker.update_rooftop_sky_ref(obs_time, "楼顶-1号光伏", -0.10, True)
    tracker.update_rooftop_sky_ref(obs_time, "楼顶-2号光伏", -0.20, True)
    tracker.update_rooftop_sky_ref(obs_time, "楼顶-3号光伏", -0.12, True)
    med, cnt = tracker.get_rooftop_sky_ref(obs_time)
    assert cnt == 3
    assert np.isclose(med, -0.12)
