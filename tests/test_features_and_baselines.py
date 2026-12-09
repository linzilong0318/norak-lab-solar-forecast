"""测试 Faiman 组件温度、折内等效 POA 倾角/方位角反演、F2 上下文构造与 4h 滚动因果防线。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from norak_solar.evaluation import build_rolling_4h_eval_frame
from norak_solar.features import (
    add_24h_static_and_context_features,
    add_poa_and_b2_columns,
    compute_erbs_decomposition,
    compute_faiman_cell_temp,
    compute_poa_for_orientation,
    fit_effective_orientations,
)
from norak_solar.weather import build_master_grid, compute_astro_table


def test_faiman_cell_temp_never_below_ambient():
    """验证 Faiman 估算的电池温度永远不低于（环境气温 + 微气候常偏），且强光低风下显著升温。"""
    tc = compute_faiman_cell_temp(
        irradiance_wm2=np.array([0.0, 50.0, 800.0]),
        t2m_c=np.array([10.0, 10.0, 30.0]),
        ws10m=np.array([25.0, 20.0, 2.0]),
        microclimate_bias_c=2.0,
    )
    assert np.all(tc >= np.array([12.0, 12.0, 32.0]) - 1e-6)
    assert tc[2] > 50.0  # 强日照 + 低风速下组件温度应远高于气温


def test_fit_effective_orientations_recovers_true_tilt_and_azimuth():
    """验证折内朝向拟合算法能从冬夏两季合成晴空功率中准确反演出真实倾角、方位角与比例系数。"""
    # 选用冬夏两季太阳高度差异大的窗口，确保倾角与方位角高度可辨识
    g1 = build_master_grid("2026-01-10 00:00:00", "2026-01-20 23:45:00")
    g2 = build_master_grid("2026-06-10 00:00:00", "2026-06-20 23:45:00")
    grid = g1.union(g2)
    astro = compute_astro_table(grid, latitude=31.024458, longitude=121.154053)

    df = astro.reset_index()
    df["station_id"] = "test_inv"
    df["is_night"] = df["solar_elevation"] <= 0.0
    df["is_valid_train"] = True
    df["ssrd_kt"] = np.where(df["is_night"], 0.0, df["cs_ghi"] * 0.95)
    df["kt_ec"] = np.where(df["is_night"], 0.0, 0.95)
    df["tcc"] = 0.05
    df["t2m_c"] = 20.0
    df["ws10m"] = 3.0

    erbs = compute_erbs_decomposition(df)
    for c in erbs.columns:
        df[c] = erbs[c].values

    # 设定真值：倾角 24°、方位角 162°（南偏东 18°）、比例系数 0.95
    true_tilt, true_azim, true_k = 24.0, 162.0, 0.95
    poa, _ = compute_poa_for_orientation(
        df["ssrd_kt"].values,
        df["dni_erbs"].values,
        df["dhi_erbs"].values,
        df["dni_extra"].values,
        df["solar_zenith"].values,
        df["solar_azimuth"].values,
        tilt_deg=true_tilt,
        azimuth_deg=true_azim,
    )
    tc = compute_faiman_cell_temp(poa, df["t2m_c"].values, df["ws10m"].values)
    df["power_norm"] = np.where(df["is_night"], 0.0, true_k * (poa / 1000.0) * (1.0 - 0.004 * (tc - 25.0)))

    ori = fit_effective_orientations(df)
    rec = ori["test_inv"]
    assert abs(rec["tilt_deg"] - true_tilt) < 1.5
    assert abs(rec["azimuth_deg"] - true_azim) < 2.0
    assert abs(rec["scale_k"] - true_k) < 0.02

    out = add_poa_and_b2_columns(df, ori)
    assert {"poa_est", "cos_aoi_est", "eff_poa_temp_adj", "y_norm_b2_physics"}.issubset(out.columns)


def test_rolling_4h_eval_strictly_uses_completed_obs_t0_minus_15m():
    """验证 4h 滚动评测严格遵守 t_obs = t0 - 15min 因果契约，篡改 t0 当期真实功率绝不影响 h=1 预测。"""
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

    # 篡改 12:00 自身实测功率：在 12:00 整触发的对 12:00 (h=1) 的预测必须丝毫不变
    panel_mut = panel.copy()
    target_ts = pd.Timestamp("2026-06-02 12:00:00")
    panel_mut.loc[panel_mut["timestamp"] == target_ts, "active_power_kw"] = 29.5
    panel_mut.loc[panel_mut["timestamp"] == target_ts, "power_norm"] = 29.5 / 21.0

    r2 = build_rolling_4h_eval_frame(panel_mut, daily_cap, "2026-06-02", "2026-06-02", horizon_steps=16)
    p1 = r1.loc[(r1["issue_time"] == target_ts) & (r1["horizon_h"] == 1), "pred_b0_4h"].iloc[0]
    p2 = r2.loc[(r2["issue_time"] == target_ts) & (r2["horizon_h"] == 1), "pred_b0_4h"].iloc[0]
    assert np.isclose(p1, p2)

    # 验证 F2 上下文特征完整无 NaN
    feat_df = add_24h_static_and_context_features(panel)
    assert feat_df["ssrd_kt_ramp_2h"].notna().all()
    assert feat_df["kt_ec_roll_std_9"].notna().all()
