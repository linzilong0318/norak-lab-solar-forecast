"""Channel A 因果装机估计与滚动起报日映射的严格因果回归测试（零未来泄漏防线）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from norak_solar.capacity import (
    attach_issue_date_causal_capacity,
    build_quality_masks,
    compute_fold_train_segment_capacity,
    estimate_channel_a_capacity,
)
from norak_solar.weather import build_master_grid, compute_astro_table


def _make_synthetic_panel() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """构造含楼顶减串（10 串 -> 8 串）与停车场南-1 限电削顶（21 kW -> 10 kW）的合成测试面板。"""
    grid = build_master_grid("2026-05-01 00:00:00", "2026-06-30 23:45:00")
    astro = compute_astro_table(grid, latitude=31.024458, longitude=121.154053)
    dates = pd.date_range("2026-05-01", "2026-06-30", freq="D")

    cfg = {
        "stations": {
            "楼顶-1号光伏": {
                "area_group": "楼顶",
                "inverter_model": "rooftop_new_120kw",
                "rated_kw": 120.0,
                "active": True,
            },
            "停车场南-1号光伏": {
                "area_group": "停车场南",
                "inverter_model": "parking_30kw",
                "rated_kw": 30.0,
                "active": True,
            },
        },
        "capacity": {"south1_hardware_slope_kw": 20.8},
        "evaluation": {"postprocess_upper_ratio": 1.15},
    }

    rows = []
    tel_rows = []
    for st, scfg in cfg["stations"].items():
        is_roof = scfg["area_group"] == "楼顶"
        sub = pd.DataFrame({"timestamp": grid, "date": grid.normalize()})
        sub["station_id"] = st
        sub["area_group"] = scfg["area_group"]
        sub["inverter_model"] = scfg["inverter_model"]
        sub["rated_kw"] = np.float32(scfg["rated_kw"])
        sub["solar_elevation_cal"] = astro["solar_elevation"].values
        sub["is_night"] = sub["solar_elevation_cal"] <= 0.0
        sub["ssrd_kt_cal"] = np.where(sub["is_night"], 0.0, astro["cs_ghi"].values * 0.85)
        sub["kt_ec_cal"] = np.where(sub["is_night"], 0.0, 0.85)
        sub["is_raw_missing"] = False
        sub["is_fault_status"] = False
        sub["is_abnormal_zero_day"] = False
        sub["is_site_outage"] = False

        if is_roof:
            # 模拟 5 月 10 串在运、6 月 1 日起变为 8 串在运
            n_str = np.where(sub["date"] < pd.Timestamp("2026-06-01"), 10.0, 8.0)
            sub["active_power_kw"] = np.where(sub["is_night"], 0.0, n_str * 7.5 * sub["ssrd_kt_cal"] / 1000.0)
            sub["pv_input_power_kw"] = sub["active_power_kw"] / 0.96
            for c in ("pv1_i", "pv2_i", "pv1_v_25c", "pv2_v_25c"):
                sub[c] = np.nan
            sub["is_curtailed_point"] = False
            for d in dates:
                eq = 10.0 if d < pd.Timestamp("2026-06-01") else 8.0
                tel_rows.append(
                    {
                        "date": d,
                        "station_id": st,
                        "telemetry_observable": True,
                        "ref_string_i_p90": 15.0,
                        "active_string_count": eq,
                        "eff_string_eq": eq,
                    }
                )
        else:
            # 模拟前 10 天正常 21 kW 出力，5 月 11 日起进入 10 kW 限电削顶且直流电压抬升
            curt_day = sub["date"] >= pd.Timestamp("2026-05-11")
            raw_p = 21.0 * sub["ssrd_kt_cal"] / 1000.0
            curtailed = (~sub["is_night"]) & curt_day & (raw_p > 10.0)
            sub["active_power_kw"] = np.where(sub["is_night"], 0.0, np.where(curtailed, 10.0, raw_p))
            sub["pv_input_power_kw"] = sub["active_power_kw"] / 0.95
            sub["pv1_v_25c"] = np.where(curtailed, 710.0, 590.0)
            sub["pv2_v_25c"] = np.where(curtailed, 715.0, 595.0)
            sub["pv1_i"] = np.where(sub["is_night"], 0.0, 15.0 * sub["ssrd_kt_cal"] / 1000.0)
            sub["pv2_i"] = np.where(sub["is_night"], 0.0, 15.0 * sub["ssrd_kt_cal"] / 1000.0)
            sub["is_curtailed_point"] = curtailed
            for d in dates:
                tel_rows.append(
                    {
                        "date": d,
                        "station_id": st,
                        "telemetry_observable": True,
                        "ref_string_i_p90": np.nan,
                        "active_string_count": np.nan,
                        "eff_string_eq": np.nan,
                    }
                )
        rows.append(sub)

    return pd.concat(rows, ignore_index=True), pd.DataFrame(tel_rows), astro, cfg


def test_channel_a_strict_causality_under_future_corruption():
    """未来篡改测试：将 cutoff 及之后的所有数据改成极端垃圾值，cutoff 及之前的因果估计必须逐比特完全一致。"""
    panel, tel, astro, cfg = _make_synthetic_panel()
    cutoff = pd.Timestamp("2026-05-25")

    cap_orig = estimate_channel_a_capacity(panel, tel, astro, cfg)

    panel_mut = panel.copy()
    fut_mask = panel_mut["date"] >= cutoff
    panel_mut.loc[fut_mask, "active_power_kw"] = 99.0
    panel_mut.loc[fut_mask, "pv1_v_25c"] = 200.0
    panel_mut.loc[fut_mask, "pv1_i"] = 0.1
    panel_mut.loc[fut_mask, "is_curtailed_point"] = False

    tel_mut = tel.copy()
    tel_mut.loc[tel_mut["date"] >= cutoff, "eff_string_eq"] = 22.0

    cap_mut = estimate_channel_a_capacity(panel_mut, tel_mut, astro, cfg)

    cols = [
        "c_eff_channel_a_kw",
        "p_clip_channel_a_kw",
        "is_curtailment_regime_causal",
        "topo_segment_id",
        "eff_string_eq_causal",
    ]
    a = cap_orig[cap_orig["date"] <= cutoff][["station_id", "date", *cols]].reset_index(drop=True)
    b = cap_mut[cap_mut["date"] <= cutoff][["station_id", "date", *cols]].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=0, atol=0)


def test_south1_curtailment_preserves_hardware_slope():
    """验证南-1 进入限电状态后，硬件有效装机斜率 C_eff (~21 kW) 被锁定，不会被限电上限 P_clip (~10 kW) 拉低。"""
    panel, tel, astro, cfg = _make_synthetic_panel()
    cap = estimate_channel_a_capacity(panel, tel, astro, cfg)
    s1_june = cap[(cap["station_id"] == "停车场南-1号光伏") & (cap["date"] >= pd.Timestamp("2026-06-01"))]
    assert s1_june["is_curtailment_regime_causal"].all()
    assert (s1_june["c_eff_channel_a_kw"] > 19.0).all()
    assert (s1_june["p_clip_channel_a_kw"].between(9.5, 10.5)).all()


def test_fold_train_segment_capacity_no_cross_fold_leak():
    """验证篡改验证折（date > train_end）的容量值不会影响训练折内部段恒定容量计算。"""
    panel, tel, astro, cfg = _make_synthetic_panel()
    cap = estimate_channel_a_capacity(panel, tel, astro, cfg)
    train_end = pd.Timestamp("2026-05-31")

    res_orig = compute_fold_train_segment_capacity(cap, train_end)
    cap_mut = cap.copy()
    cap_mut.loc[cap_mut["date"] > train_end, "c_eff_channel_a_kw"] = 999.0
    res_mut = compute_fold_train_segment_capacity(cap_mut, train_end)
    pd.testing.assert_frame_equal(res_orig, res_mut)


def test_issue_date_causal_mapping_blocks_cross_midnight_peek():
    """验证第 d 日晚起报第 d+1 日目标时，必须使用第 d 日的因果容量（<= d-1），禁止偷看 d+1 日容量。"""
    daily_cap = pd.DataFrame(
        {
            "station_id": ["楼顶-1号光伏", "楼顶-1号光伏"],
            "date": [pd.Timestamp("2026-06-01"), pd.Timestamp("2026-06-02")],
            "c_eff_channel_a_kw": [60.0, 90.0],
            "p_clip_channel_a_kw": [138.0, 138.0],
            "is_curtailment_regime_causal": [False, False],
        }
    )
    rolling = pd.DataFrame(
        {
            "station_id": ["楼顶-1号光伏", "楼顶-1号光伏"],
            "issue_time": [pd.Timestamp("2026-06-01 20:00:00"), pd.Timestamp("2026-06-02 08:00:00")],
            "target_time": [pd.Timestamp("2026-06-02 12:00:00"), pd.Timestamp("2026-06-02 12:00:00")],
        }
    )
    out = attach_issue_date_causal_capacity(rolling, daily_cap)
    assert out.loc[0, "c_eff_issue_causal_kw"] == 60.0
    assert out.loc[1, "c_eff_issue_causal_kw"] == 90.0


def test_quality_masks_and_channel_a_handle_object_bool_nan_columns():
    """回归测试（P0-1）：含 NaN 的 object 类型布尔列（pandas 3.x left-merge 典型产物）必须正确屏蔽异常零日。"""
    panel, tel, astro, cfg = _make_synthetic_panel()
    abn_day = pd.Timestamp("2026-05-15")
    # 故意构造 object dtype 且含 np.nan 的布尔列，复现 pandas 3.1.2 `~object` 静默失效陷阱
    abn_col = pd.Series(np.nan, index=panel.index, dtype="object")
    abn_col.loc[panel["date"] == abn_day] = True
    panel["is_abnormal_zero_day"] = abn_col
    panel["is_rooftop_gateway_outage"] = False
    panel["is_ec_ssrd_missing"] = pd.Series(False, index=panel.index, dtype="object")
    panel["power_norm"] = panel["active_power_kw"] / 75.0

    masked = build_quality_masks(panel)
    assert masked["is_valid_eval_net"].dtype == bool
    assert masked["is_valid_train"].dtype == bool
    abn_rows = masked["date"] == abn_day
    assert (~masked.loc[abn_rows, "is_valid_eval_net"]).all()
    assert (~masked.loc[abn_rows, "is_valid_train"]).all()
    assert masked.loc[~abn_rows, "is_valid_eval_net"].any()

    # estimate_channel_a_capacity 中也必须过滤掉 object-dtype 的 is_abnormal_zero_day 行
    cap = estimate_channel_a_capacity(panel, tel, astro, cfg)
    abn_cap = cap[cap["date"] == abn_day]
    assert (abn_cap["n_nc_obs"] == 0).all()


def test_rooftop_channel_a_suppresses_1day_outlier_and_tracks_2day_step():
    """回归测试（A2）：楼顶通道 A 必须吸收单日组串异常毛刺，同时准确锁定连续 2 日确认的真实减串阶跃。"""
    panel, tel, astro, cfg = _make_synthetic_panel()
    tel_mod = tel.copy()
    # 在 5 月 15 日注入 1 天单日异常掉串（10 -> 5 -> 10）
    spike_mask = (tel_mod["station_id"] == "楼顶-1号光伏") & (tel_mod["date"] == pd.Timestamp("2026-05-15"))
    tel_mod.loc[spike_mask, "eff_string_eq"] = 5.0
    tel_mod.loc[spike_mask, "active_string_count"] = 5.0

    cap = estimate_channel_a_capacity(panel, tel_mod, astro, cfg)
    r1 = cap[cap["station_id"] == "楼顶-1号光伏"].set_index("date")

    # 单日毛刺不得触发拓扑重置，也不得拉塌 5 月 16 日的有效容量
    assert not bool(r1.loc[pd.Timestamp("2026-05-15"), "channel_a_topo_reset"])
    assert r1.loc[pd.Timestamp("2026-05-16"), "eff_string_eq_causal"] > 9.5

    # 6 月 1 日起真实永久减串（10 -> 8），在连续 2 个可观测日（6 月 2 日）确认重置并于 6 月 3 日生效
    assert bool(r1.loc[pd.Timestamp("2026-06-02"), "channel_a_topo_reset"])
    assert np.isclose(r1.loc[pd.Timestamp("2026-06-03"), "eff_string_eq_causal"], 8.0, atol=0.1)
