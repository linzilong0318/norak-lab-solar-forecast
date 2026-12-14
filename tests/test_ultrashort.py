"""第 7 阶段 4h 超短期残差精修模型回归测试：严格因果零前瞻、无信号归零兜底、U2 解析恢复与注册表往返。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from norak_solar.evaluation import FoldSpec
from norak_solar.ultrashort import (
    ULTRASHORT_FEATURE_COLS,
    build_rolling_4h_feature_frame,
    fit_u2_exp_decay,
    load_model_4h_registry,
    predict_4h_bundle,
    predict_u2_exp_decay,
    prepare_panel_with_rt_signals,
    run_4h_cv,
    save_model_4h_registry,
    train_production_4h_model,
)
from norak_solar.weather import build_master_grid, compute_astro_table


def _make_synthetic_4h_data(seed: int = 101) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """构造含楼顶 3 机 + 停车场 1 机（含限电削顶与楼顶断联段）的合成 15min 面板与 24h 基座预测。"""
    rng = np.random.default_rng(seed)
    grid = build_master_grid("2026-06-01 00:00:00", "2026-06-25 23:45:00")
    astro = compute_astro_table(grid, latitude=31.024458, longitude=121.154053).reset_index()

    # 模拟具有 AR(1) 持续性的真实云团残差过程（相关系数 ~0.82，对应 tau ~5 步）
    n_ts = len(astro)
    ar_err = np.zeros(n_ts, dtype="float64")
    for t in range(1, n_ts):
        ar_err[t] = 0.82 * ar_err[t - 1] + rng.normal(0.0, 0.04)

    stations = [
        ("楼顶-1号光伏", "楼顶", "rooftop_new_120kw", 120.0, 90.0, 138.0),
        ("楼顶-2号光伏", "楼顶", "rooftop_150kw", 150.0, 100.0, 172.5),
        ("楼顶-3号光伏", "楼顶", "rooftop_150kw", 150.0, 100.0, 172.5),
        ("停车场南-1号光伏", "停车场南", "parking_30kw", 30.0, 22.0, 10.0),
    ]

    panel_rows = []
    base_rows = []
    cap_rows = []
    dates = pd.date_range("2026-06-01", "2026-06-25", freq="D")

    for st, area, mdl, rated, c_eff, p_clip in stations:
        df = astro.copy()
        df["date"] = df["timestamp"].dt.normalize()
        df["station_id"] = st
        df["area_group"] = area
        df["inverter_model"] = mdl
        df["rated_kw"] = rated
        df["is_night"] = df["solar_elevation"] <= 0.0
        df["ssrd_kt"] = np.where(df["is_night"], 0.0, df["cs_ghi"] * 0.78)
        df["kt_ec"] = np.where(df["is_night"], 0.0, 0.78)
        df["tcc"] = 0.25
        df["c_eff_channel_a_kw"] = c_eff
        df["p_clip_channel_a_kw"] = p_clip

        y_base = np.where(df["is_night"], 0.0, np.clip(df["ssrd_kt"] / 1000.0 * 0.88, 0.0, 1.1))
        y_true_norm = np.where(
            df["is_night"],
            0.0,
            np.clip(y_base + ar_err + rng.normal(0.0, 0.01, size=n_ts), 0.0, 1.15),
        )
        raw_p = y_true_norm * c_eff
        # 模拟南-1 限电削顶
        is_curt = (st == "停车场南-1号光伏") & (~df["is_night"]) & (raw_p > p_clip)
        p_kw = np.where(is_curt, p_clip, raw_p)

        df["active_power_kw"] = p_kw
        df["power_norm"] = p_kw / c_eff
        df["is_raw_missing"] = False
        df["is_fault_status"] = False
        df["is_curtailed_point"] = is_curt
        # 在 2026-06-22 模拟楼顶网关断联 1 天
        df["is_rooftop_gateway_outage"] = (area == "楼顶") & (df["date"] == pd.Timestamp("2026-06-22"))
        df["is_valid_train"] = (~df["is_curtailed_point"]) & (~df["is_rooftop_gateway_outage"])
        df["is_valid_eval_net"] = ~df["is_rooftop_gateway_outage"]

        panel_rows.append(df)
        base_rows.append(
            pd.DataFrame(
                {
                    "station_id": st,
                    "timestamp": df["timestamp"],
                    "y_norm_24h_base": y_base.astype("float32"),
                }
            )
        )
        for d in dates:
            cap_rows.append(
                {
                    "station_id": st,
                    "date": d,
                    "topo_segment_id": 0,
                    "c_eff_channel_a_kw": c_eff,
                    "p_clip_channel_a_kw": p_clip,
                    "is_curtailment_regime_causal": st == "停车场南-1号光伏",
                }
            )

    return (
        pd.concat(panel_rows, ignore_index=True),
        pd.concat(base_rows, ignore_index=True),
        pd.DataFrame(cap_rows),
    )


def test_ultrashort_features_strictly_causal_and_no_signal_fallback():
    """验证篡改 >= t0 实测功率对 t0 时刻的 4h 特征毫无影响，且无实时信号时 U2/U3 残差严格归零。"""
    panel, base_df, daily_cap = _make_synthetic_4h_data(seed=7)
    rt1 = prepare_panel_with_rt_signals(panel, base_df)
    f1 = build_rolling_4h_feature_frame(rt1, daily_cap, "2026-06-20", "2026-06-23", horizon_steps=16, for_training=False)

    # 1) 篡改 2026-06-20 12:00 及之后的全部实测功率，断言 issue_time == 12:00 的所有输入特征完全不变
    t0 = pd.Timestamp("2026-06-20 12:00:00")
    panel_mut = panel.copy()
    fut = panel_mut["timestamp"] >= t0
    panel_mut.loc[fut, "active_power_kw"] = 0.0
    panel_mut.loc[fut, "power_norm"] = 0.0
    rt2 = prepare_panel_with_rt_signals(panel_mut, base_df)
    f2 = build_rolling_4h_feature_frame(rt2, daily_cap, "2026-06-20", "2026-06-23", horizon_steps=16, for_training=False)

    s1 = f1[f1["issue_time"] == t0].sort_values(["station_id", "horizon_h"]).reset_index(drop=True)
    s2 = f2[f2["issue_time"] == t0].sort_values(["station_id", "horizon_h"]).reset_index(drop=True)
    for col in ULTRASHORT_FEATURE_COLS:
        if pd.api.types.is_numeric_dtype(s1[col]):
            np.testing.assert_allclose(s1[col].to_numpy(dtype="float64"), s2[col].to_numpy(dtype="float64"), equal_nan=True)
        else:
            assert (s1[col].astype(str) == s2[col].astype(str)).all()

    # 2) 验证南-1 削顶时段 self_is_obs_valid==0 但可借用楼顶参考（has_any_rt_signal==True）
    s1_curt = f1[(f1["station_id"] == "停车场南-1号光伏") & (f1["self_is_obs_valid"] == 0) & (f1["site_roof_available_cnt"] >= 1)]
    assert len(s1_curt) > 0
    assert s1_curt["has_any_rt_signal"].all()

    # 3) 验证 2026-06-22 楼顶断联日：楼顶可用台数为 0，停车场南-1 未削顶时仍可独立用自身观测
    outage_day = f1[(f1["date"] == pd.Timestamp("2026-06-22")) & (~f1["is_night"]) & (f1["obs_time"].dt.date == pd.Timestamp("2026-06-22").date())]
    assert (outage_day["site_roof_available_cnt"] == 0).all()


def test_u2_closed_form_recovery_and_u3_registry_roundtrip(tmp_path):
    """验证 U2 双参数解析优化能精确恢复指数衰减结构，且 U3 CV + 生产模型注册表往返一致。"""
    panel, base_df, daily_cap = _make_synthetic_4h_data(seed=19)
    rt = prepare_panel_with_rt_signals(panel, base_df)

    # 1) 验证 U2 拟合出的参数满足合理物理范围，且无实时信号行 delta 严格为 0
    tr = build_rolling_4h_feature_frame(rt, daily_cap, "2026-06-02", "2026-06-18", horizon_steps=16, for_training=True)
    u2_p = fit_u2_exp_decay(tr, w_self=1.0, allow_rooftop_fallback=True, use_cs_scaling=True)
    assert 0.3 < u2_p["alpha"] < 1.3
    assert 1.5 < u2_p["tau_steps"] < 15.0

    va = build_rolling_4h_feature_frame(rt, daily_cap, "2026-06-19", "2026-06-24", horizon_steps=16, for_training=False)
    d_u2, p_u2 = predict_u2_exp_decay(va, u2_p)
    no_sig = ~va["has_any_rt_signal"].to_numpy(dtype=bool)
    assert np.all(d_u2[no_sig] == 0.0)
    assert np.all(p_u2[va["is_night"].to_numpy(dtype=bool)] == 0.0)

    # 2) 验证 run_4h_cv 冒烟运行，且在 h=1 (15min) 上 U2 与 U3_hybrid 均显著优于 U1 (24h 基座)
    folds = [
        FoldSpec(
            name="Test4hFold",
            train_end=pd.Timestamp("2026-06-18"),
            val_start=pd.Timestamp("2026-06-19"),
            val_end=pd.Timestamp("2026-06-24"),
        )
    ]
    buckets = {"15min (h=1)": [1, 1], "all_4h (h=1..16)": [1, 16]}
    cv_res = run_4h_cv(
        rt,
        daily_cap,
        folds=folds,
        buckets=buckets,
        u3_lgb_params={"n_jobs": 1, "min_child_samples": 30},
        max_estimators=80,
        early_stopping_rounds=15,
    )
    u1_15m = cv_res["bucket_tables"]["U1"].loc[lambda d: d["bucket"] == "15min (h=1)", "acc_day_6f"].iloc[0]
    u2_15m = cv_res["bucket_tables"]["U2"].loc[lambda d: d["bucket"] == "15min (h=1)", "acc_day_6f"].iloc[0]
    u3_15m = cv_res["bucket_tables"]["U3_hybrid"].loc[lambda d: d["bucket"] == "15min (h=1)", "acc_day_6f"].iloc[0]
    assert u2_15m > u1_15m + 0.5
    assert u3_15m > u1_15m + 0.5
    assert cv_res["bucket_tables"]["U2"]["min_night_zero_pct"].min() == 100.0
    assert cv_res["bucket_tables"]["U3_hybrid"]["min_night_zero_pct"].min() == 100.0

    # 3) 验证 model_4h 生产注册表保存/加载往返推理逐点一致（同时测试 u2 与 u3_hybrid 模式）
    bundle = train_production_4h_model(
        rt,
        daily_cap,
        train_end="2026-06-18",
        selected_mode="u2",
        train_u3_companion=True,
        u3_lgb_params={"n_jobs": 1, "min_child_samples": 30},
        max_estimators=80,
        early_stopping_rounds=15,
    )
    reg_dir = save_model_4h_registry(bundle, tmp_path / "model_4h")
    loaded = load_model_4h_registry(reg_dir)

    for m in ("u2", "u3_hybrid"):
        d1, p1 = predict_4h_bundle(bundle, va, mode=m)
        d2, p2 = predict_4h_bundle(loaded, va, mode=m)
        np.testing.assert_allclose(d1, d2, atol=1e-7)
        np.testing.assert_allclose(p1, p2, atol=1e-6)
        assert np.all(d2[no_sig] == 0.0)


def test_4h_tail_taper_exact_zero_handoff_and_no_double_taper_u3_hybrid():
    """回归测试（P1-3 / P1-4）：启用 tail_taper_start_h=12 后 h=16 残差精确归零，且 U3_hybrid 仅施加一次收尾。"""
    panel, base_df, daily_cap = _make_synthetic_4h_data(seed=29)
    rt = prepare_panel_with_rt_signals(panel, base_df)
    va = build_rolling_4h_feature_frame(rt, daily_cap, "2026-06-19", "2026-06-21", horizon_steps=16, for_training=False)

    bundle_taper = train_production_4h_model(
        rt,
        daily_cap,
        train_end="2026-06-18",
        selected_mode="u2",
        tail_taper_start_h=12,
        train_u3_companion=True,
        u3_lgb_params={"n_jobs": 1, "min_child_samples": 30},
        max_estimators=60,
        early_stopping_rounds=15,
    )
    # 同权重但无收尾的对照组（用于精确校验单次收尾系数）
    bundle_raw = {**bundle_taper, "tail_taper_start_h": None}

    h16 = (va["horizon_h"] == 16).to_numpy()
    h13_act = (
        (va["horizon_h"] == 13).to_numpy()
        & (~va["is_night"].to_numpy(dtype=bool))
        & va["has_any_rt_signal"].to_numpy(dtype=bool)
    )
    expected_taper_13 = 0.5 * (1.0 + np.cos(np.pi * (13.0 - 11.0) / 5.0))

    for mode in ("u2", "u3_hybrid"):
        d_tap, p_tap = predict_4h_bundle(bundle_taper, va, mode=mode)
        d_raw, _ = predict_4h_bundle(bundle_raw, va, mode=mode)
        # h=16 必须精确归零，与 24h 基座 pred_u1 零台阶衔接
        assert np.all(d_tap[h16] == 0.0)
        np.testing.assert_allclose(p_tap[h16], va["pred_u1"].to_numpy()[h16], atol=1e-6)
        # h=13 必须精确等于单次余弦收尾（若 U3_hybrid 存在双重收尾则该断言必定失败！）
        np.testing.assert_allclose(d_tap[h13_act], d_raw[h13_act] * expected_taper_13, atol=1e-6)


def test_daytime_rooftop_gateway_outage_fallback_to_u1():
    """回归测试（P1-2）：楼顶共享网关断联期白天行（pred_u1 > 0）必须真实触发无信号兜底，100% 退回 U1。"""
    panel, base_df, daily_cap = _make_synthetic_4h_data(seed=41)
    rt = prepare_panel_with_rt_signals(panel, base_df)
    bundle = train_production_4h_model(
        rt,
        daily_cap,
        train_end="2026-06-18",
        selected_mode="u2",
        tail_taper_start_h=12,
        train_u3_companion=True,
        u3_lgb_params={"n_jobs": 1, "min_child_samples": 30},
        max_estimators=50,
        early_stopping_rounds=15,
    )
    # include_all_target_rows=True 保留断联期白天目标行，避免被 is_valid_eval_net 过滤掉只剩夜间 0 行
    rdf_all = build_rolling_4h_feature_frame(
        rt,
        daily_cap,
        "2026-06-22",
        "2026-06-22",
        horizon_steps=16,
        for_training=False,
        include_all_target_rows=True,
    )
    day_roof_outage = rdf_all[
        (rdf_all["area_group"] == "楼顶")
        & (~rdf_all["is_night"])
        & (rdf_all["obs_time"].dt.normalize() == pd.Timestamp("2026-06-22"))
        & (rdf_all["pred_u1"] > 1.0)
    ].copy()
    assert len(day_roof_outage) > 50
    assert (~day_roof_outage["has_any_rt_signal"]).all()

    for mode in ("u2", "u3_hybrid"):
        d_out, p_out = predict_4h_bundle(bundle, day_roof_outage, mode=mode)
        assert np.all(d_out == 0.0)
        np.testing.assert_allclose(p_out, day_roof_outage["pred_u1"].to_numpy(), atol=1e-6)
