"""测试 Faiman 温度代理特征、F2 上下文构造、Clean23 注册表以及 4h 滚动严格因果防线。"""

from __future__ import annotations

import numpy as np
import pandas as pd

import pytest

from norak_solar.evaluation import build_rolling_4h_eval_frame, predict_b0_24h_persistence
from norak_solar.features import (
    CLEAN23_COLS,
    add_24h_static_and_context_features,
    compute_faiman_cell_temp,
    get_feature_list,
)
from norak_solar.weather import build_master_grid, compute_astro_table


def test_faiman_cell_temp_never_below_ambient():
    """验证 Faiman 估算的电池温度代理特征永远不低于（环境气温 + 微气候常偏），且强光低风下显著升温。"""
    tc = compute_faiman_cell_temp(
        irradiance_wm2=np.array([0.0, 50.0, 800.0]),
        t2m_c=np.array([10.0, 10.0, 30.0]),
        ws10m=np.array([25.0, 20.0, 2.0]),
        microclimate_bias_c=2.0,
    )
    assert np.all(tc >= np.array([12.0, 12.0, 32.0]) - 1e-6)
    assert tc[2] > 50.0  # 强日照 + 低风速下组件温度应远高于气温


def test_feature_registry_and_clean23_consistency():
    """验证特征注册表（F0/F1/F2/F3）不含已剔除的斜面 POA 字段，且 Clean23 为 23 维纯净子集。"""
    full_27 = get_feature_list(["F0", "F1", "F2", "F3"], include_station_id=True)
    assert full_27 == get_feature_list(["F0", "F1a", "F2", "F3"], include_station_id=True)
    assert len(full_27) == 27
    assert len(CLEAN23_COLS) == 23
    assert set(CLEAN23_COLS).issubset(set(full_27))
    assert set(full_27) - set(CLEAN23_COLS) == {"rh", "sp_kpa", "tp_lin", "is_afternoon"}
    for removed in ("poa_est", "cos_aoi_est", "eff_poa_temp_adj", "lcc", "mcc", "hcc"):
        assert removed not in full_27


def test_rolling_4h_eval_strictly_uses_completed_obs_t0_minus_15m_without_intraday_peek():
    """验证 4h 滚动评测严格遵守 t_obs = t0 - 15min 因果契约，且不依赖整日事后标志。"""
    grid = build_master_grid("2026-06-01 00:00:00", "2026-06-03 23:45:00")
    astro = compute_astro_table(grid, latitude=31.024458, longitude=121.154053)
    panel = astro.reset_index()
    panel["date"] = panel["timestamp"].dt.normalize()
    panel["station_id"] = "停车场南-3号光伏"
    panel["area_group"] = "停车场南"
    panel["inverter_model"] = "parking_30kw"
    panel["rated_kw"] = 30.0
    panel["is_night"] = panel["solar_elevation"] <= 0.0
    panel["ssrd_kt"] = np.where(panel["is_night"], 0.0, panel["cs_ghi"] * 0.8)
    panel["kt_ec"] = np.where(panel["is_night"], 0.0, 0.8)
    panel["tcc"] = 0.2
    panel["t2m_c"] = 25.0
    panel["ws10m"] = 2.5
    panel["c_eff_channel_a_kw"] = 21.0
    panel["p_clip_channel_a_kw"] = 34.5
    panel["active_power_kw"] = np.where(panel["is_night"], 0.0, 21.0 * panel["cs_ghi"] * 0.7 / 1000.0)
    panel["power_norm"] = panel["active_power_kw"] / 21.0
    panel["is_raw_missing"] = False
    panel["is_fault_status"] = False
    panel["is_curtailed_point"] = False
    panel["is_rooftop_gateway_outage"] = False
    panel["is_abnormal_zero_day"] = False
    panel["is_site_outage"] = False
    panel["is_valid_train"] = True
    panel["is_valid_eval_net"] = True

    daily_cap = pd.DataFrame(
        {
            "station_id": ["停车场南-3号光伏"] * 3,
            "date": pd.date_range("2026-06-01", "2026-06-03", freq="D"),
            "c_eff_channel_a_kw": [21.0, 21.0, 21.0],
            "p_clip_channel_a_kw": [34.5, 34.5, 34.5],
            "is_curtailment_regime_causal": [False, False, False],
        }
    )

    r1 = build_rolling_4h_eval_frame(panel, daily_cap, "2026-06-02", "2026-06-02", horizon_steps=16)
    # 断言时间契约（同时隐含防 int8 溢出回归检查：h=16 时 16*15=240 分钟）
    assert ((r1["issue_time"] - r1["obs_time"]) == pd.Timedelta(minutes=15)).all()
    assert ((r1["timestamp"] - r1["obs_time"]) == pd.to_timedelta(r1["horizon_h"] * 15, unit="min")).all()

    # 1) 篡改 12:00 自身实测功率：在 12:00 整触发的对 12:00 (h=1) 的预测必须丝毫不变
    panel_mut = panel.copy()
    target_ts = pd.Timestamp("2026-06-02 12:00:00")
    panel_mut.loc[panel_mut["timestamp"] == target_ts, "active_power_kw"] = 29.5
    panel_mut.loc[panel_mut["timestamp"] == target_ts, "power_norm"] = 29.5 / 21.0
    # 2) 篡改整日事后标记 is_abnormal_zero_day / is_valid_train：不得影响日内瞬时可用判断 obs_valid_t0
    panel_mut.loc[panel_mut["date"] == pd.Timestamp("2026-06-02"), "is_abnormal_zero_day"] = True
    panel_mut.loc[panel_mut["date"] == pd.Timestamp("2026-06-02"), "is_valid_train"] = False

    r2 = build_rolling_4h_eval_frame(panel_mut, daily_cap, "2026-06-02", "2026-06-02", horizon_steps=16)
    p1 = r1.loc[(r1["issue_time"] == target_ts) & (r1["horizon_h"] == 1), "pred_b0_4h"].iloc[0]
    p2 = r2.loc[(r2["issue_time"] == target_ts) & (r2["horizon_h"] == 1), "pred_b0_4h"].iloc[0]
    assert np.isclose(p1, p2)

    # 验证 F2 上下文特征完整无 NaN
    feat_df = add_24h_static_and_context_features(panel)
    assert feat_df["ssrd_kt_ramp_2h"].notna().all()
    assert feat_df["kt_ec_roll_std_9"].notna().all()


def test_b0_24h_persistence_matches_same_time_of_day_never_crosses_night():
    """回归测试（P1-5）：B0_24h 缺测前向填充必须沿用相同日内时刻 HH:MM，严禁把昨日日落填进今日日出。"""
    grid = build_master_grid("2026-06-01 00:00:00", "2026-06-03 23:45:00")
    astro = compute_astro_table(grid, latitude=31.024458, longitude=121.154053).reset_index()
    astro["station_id"] = "停车场南-3号光伏"
    astro["rated_kw"] = 30.0
    astro["c_eff_channel_a_kw"] = 20.0
    astro["p_clip_channel_a_kw"] = 34.5
    astro["is_valid_eval_net"] = True

    # 设定不同日内时刻的观测 kt：07:00 为 0.40，17:00 为 0.95，其余为 0.70
    kt_true = np.full(len(astro), 0.70, dtype="float64")
    is_0700 = (astro["timestamp"].dt.hour == 7) & (astro["timestamp"].dt.minute == 0)
    is_1700 = (astro["timestamp"].dt.hour == 17) & (astro["timestamp"].dt.minute == 0)
    kt_true[is_0700] = 0.40
    kt_true[is_1700] = 0.95
    # 第 2 天 07:00 缺测，但第 2 天 17:00 正常且观测 kt=0.20
    d2_0700 = (astro["timestamp"] == pd.Timestamp("2026-06-02 07:00:00"))
    d2_1700 = (astro["timestamp"] == pd.Timestamp("2026-06-02 17:00:00"))
    astro.loc[d2_0700, "is_valid_eval_net"] = False
    kt_true[d2_1700] = 0.20

    astro["power_norm"] = np.where(astro["solar_elevation"] > 0.0, kt_true * (astro["cs_ghi"] / 1000.0), 0.0)
    pred_b0 = predict_b0_24h_persistence(astro)

    # 第 3 天 07:00 应回溯沿用第 1 天 07:00 的 kt=0.40，绝不能错用第 2 天 17:00 的 kt=0.20
    idx_d3_0700 = astro.index[astro["timestamp"] == pd.Timestamp("2026-06-03 07:00:00")][0]
    expected_kw = 0.40 * (float(astro.loc[idx_d3_0700, "cs_ghi"]) / 1000.0) * 20.0
    assert np.isclose(pred_b0[idx_d3_0700], expected_kw, atol=1e-4)


def test_context_features_regular_grid_alignment_and_buffer_check():
    """回归测试（P2）：气象时间戳存在内部断档时，F2 滞后特征严禁跨断档错行；线上校验模式应拦截断档或过短缓冲。"""
    grid = build_master_grid("2026-06-01 06:00:00", "2026-06-01 16:00:00")
    astro = compute_astro_table(grid, latitude=31.024458, longitude=121.154053).reset_index()
    astro["station_id"] = "楼顶-1号光伏"
    astro["area_group"] = "楼顶"
    astro["inverter_model"] = "rooftop_new_120kw"
    astro["ssrd_kt"] = np.linspace(100.0, 900.0, len(astro))
    astro["kt_ec"] = 0.8
    astro["tcc"] = 0.2
    astro["t2m_c"] = 25.0
    astro["ws10m"] = 2.0

    # 正常连续 >= 25 步通过线上缓冲校验
    ok_df = add_24h_static_and_context_features(astro, require_context_buffer=True)
    assert ok_df["ssrd_kt_lag4"].notna().all()

    # 故意挖去 10:00 ~ 11:45 共 2 小时断档
    gapped = astro[(astro["timestamp"] < "2026-06-01 10:00:00") | (astro["timestamp"] >= "2026-06-01 12:00:00")].copy()
    feat_gap = add_24h_static_and_context_features(gapped, require_context_buffer=False)
    # 12:00 的 lag4 (11:00) 落入断档区，必须为 NaN 而非错拉 09:00 的数值
    val_1200_lag4 = feat_gap.loc[feat_gap["timestamp"] == pd.Timestamp("2026-06-01 12:00:00"), "ssrd_kt_lag4"].iloc[0]
    assert pd.isna(val_1200_lag4)

    with pytest.raises(ValueError, match="断档"):
        add_24h_static_and_context_features(gapped, require_context_buffer=True)

    with pytest.raises(ValueError, match="至少 25 步"):
        add_24h_static_and_context_features(astro.iloc[:10].copy(), require_context_buffer=True)
