"""测试纯时序内层早停划分、24h 模型 M1/M3 交叉验证引擎及多折不等长 OOF 置换重要性。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from norak_solar.evaluation import FoldSpec
from norak_solar.features import add_24h_static_and_context_features, get_feature_list
from norak_solar.modeling import (
    build_mixed_weather_train_df,
    compute_oof_permutation_importance,
    evaluate_24h_cross_midnight_capacity,
    evaluate_oof_blend,
    load_model_24h_registry,
    make_temporal_inner_split,
    predict_24h_bundle,
    run_24h_cv,
    save_model_24h_registry,
    train_production_24h_model,
)
from norak_solar.weather import build_master_grid, compute_astro_table


def test_temporal_inner_split_is_strictly_chronological_by_day():
    """验证内层早停划分严格按完整自然日切分，训练集最大日期严格早于验证集最小日期。"""
    dates = pd.Series(pd.date_range("2026-01-01", "2026-03-31", freq="D").repeat(10))
    tr_m, va_m = make_temporal_inner_split(dates, val_ratio=0.15, min_val_days=14)
    assert tr_m.sum() > 0 and va_m.sum() > 0
    assert (tr_m & va_m).sum() == 0
    assert (tr_m | va_m).all()
    assert dates[tr_m].max() < dates[va_m].min()


def test_run_24h_cv_m1_and_m3_smoke_and_night_zero():
    """验证 M1/M3 24h CV 全流程、夜间 100% 精确归零，以及跨不等长多折的 OOF 置换重要性计算。"""
    grid = build_master_grid("2026-05-01 00:00:00", "2026-06-15 23:45:00")
    astro = compute_astro_table(grid, latitude=31.024458, longitude=121.154053)
    rng = np.random.default_rng(1)

    rows = []
    for st, area, mdl, rkw, ceff in [
        ("楼顶-1号光伏", "楼顶", "rooftop_new_120kw", 120.0, 65.0),
        ("停车场南-3号光伏", "停车场南", "parking_30kw", 30.0, 21.0),
    ]:
        df = astro.reset_index()
        df["date"] = df["timestamp"].dt.normalize()
        df["station_id"] = st
        df["area_group"] = area
        df["inverter_model"] = mdl
        df["rated_kw"] = rkw
        df["is_night"] = df["solar_elevation"] <= 0.0
        df["ssrd_kt"] = np.where(df["is_night"], 0.0, df["cs_ghi"] * 0.85)
        df["kt_ec"] = np.where(df["is_night"], 0.0, 0.85)
        df["tcc"] = 0.15
        df["t2m_c"] = 25.0
        df["ws10m"] = 2.5
        df["rh"] = 0.6
        df["sp_kpa"] = 101.2
        df["tp_lin"] = 0.0
        df["c_eff_channel_a_kw"] = ceff
        df["p_clip_channel_a_kw"] = rkw * 1.15
        noise = rng.normal(0, 0.02, len(df))
        yn = np.where(df["is_night"], 0.0, np.clip(df["ssrd_kt"] / 1000.0 + noise, 0.0, 1.1))
        df["power_norm"] = yn
        df["active_power_kw"] = yn * ceff
        df["is_valid_train"] = True
        df["is_valid_eval_net"] = True
        rows.append(df)

    panel = add_24h_static_and_context_features(pd.concat(rows, ignore_index=True))
    # 故意构造两个天数不等的验证折（5 天 vs 7 天），用于回归防范循环闭包绑定 bug
    folds = [
        FoldSpec(
            name="TestFold1",
            train_end=pd.Timestamp("2026-06-03"),
            val_start=pd.Timestamp("2026-06-04"),
            val_end=pd.Timestamp("2026-06-08"),
        ),
        FoldSpec(
            name="TestFold2",
            train_end=pd.Timestamp("2026-06-08"),
            val_start=pd.Timestamp("2026-06-09"),
            val_end=pd.Timestamp("2026-06-15"),
        ),
    ]
    feats = get_feature_list(["F0", "F1"], include_station_id=True)
    for arch in ("M3", "M1"):
        res = run_24h_cv(
            panel,
            panel,
            feats,
            folds,
            arch=arch,
            lgb_params={"n_jobs": 1, "min_child_samples": 20},
            return_models=(arch == "M3"),
        )
        assert res["fold_mean_summary"]["acc_day_6f"] > 95.0
        assert res["overall_oof_summary"]["min_night_zero_pct"] == 100.0
        if arch == "M3":
            pi = compute_oof_permutation_importance(res["oof_df"], res["models"], feats, n_repeats=2)
            assert len(pi) == len(feats)
            assert pi.iloc[0]["feature"] in ("ssrd_kt", "eff_ghi_temp_adj", "cs_ghi")


def _make_synthetic_panel(seed: int = 7) -> pd.DataFrame:
    """构造覆盖楼顶与停车场 4 台代表机组的合成 15min 面板，用于测试 M2a/M2b、多算法族与模型注册表。"""
    grid = build_master_grid("2026-05-01 00:00:00", "2026-06-15 23:45:00")
    astro = compute_astro_table(grid, latitude=31.024458, longitude=121.154053)
    rng = np.random.default_rng(seed)

    rows = []
    for st, area, mdl, rkw, ceff in [
        ("楼顶-1号光伏", "楼顶", "rooftop_new_120kw", 120.0, 65.0),
        ("楼顶-2号光伏", "楼顶", "rooftop_150kw", 150.0, 110.0),
        ("停车场南-3号光伏", "停车场南", "parking_30kw", 30.0, 21.0),
        ("停车场北-5号光伏", "停车场北", "parking_30kw", 30.0, 15.0),
    ]:
        df = astro.reset_index()
        df["date"] = df["timestamp"].dt.normalize()
        df["station_id"] = st
        df["area_group"] = area
        df["inverter_model"] = mdl
        df["rated_kw"] = rkw
        df["is_night"] = df["solar_elevation"] <= 0.0
        df["ssrd_kt"] = np.where(df["is_night"], 0.0, df["cs_ghi"] * 0.85)
        df["kt_ec"] = np.where(df["is_night"], 0.0, 0.85)
        df["tcc"] = 0.15
        df["t2m_c"] = 25.0
        df["ws10m"] = 2.5
        df["rh"] = 0.6
        df["sp_kpa"] = 101.2
        df["tp_lin"] = 0.0
        df["c_eff_channel_a_kw"] = ceff
        df["p_clip_channel_a_kw"] = rkw * 1.15
        noise = rng.normal(0, 0.02, len(df))
        yn = np.where(df["is_night"], 0.0, np.clip(df["ssrd_kt"] / 1000.0 + noise, 0.0, 1.1))
        df["power_norm"] = yn
        df["active_power_kw"] = yn * ceff
        df["is_valid_train"] = True
        df["is_valid_eval_net"] = True
        rows.append(df)
    return add_24h_static_and_context_features(pd.concat(rows, ignore_index=True))


def test_m2a_m2b_and_t3_mixed_split_zero_day_leak():
    """验证 M2a/M2b 分组架构、T3 混合训练内层按日零泄漏，以及 extra_val_dfs 同步评测。"""
    panel_d1 = _make_synthetic_panel(seed=11)
    panel_d0 = panel_d1.copy()
    panel_d0["ssrd_kt"] = panel_d0["ssrd_kt"] * 0.99

    mixed = build_mixed_weather_train_df(panel_d0, panel_d1, weight_day0=1.0, weight_day1=1.0)
    assert len(mixed) == 2 * len(panel_d1)
    # 验证同一日历日绝不会同时出现在内层训练集与内层验证集
    tr_m, va_m = make_temporal_inner_split(mixed["date"], val_ratio=0.15, min_val_days=7)
    assert set(mixed.loc[tr_m, "date"]).isdisjoint(set(mixed.loc[va_m, "date"]))

    folds = [
        FoldSpec(
            name="TestFold1",
            train_end=pd.Timestamp("2026-06-05"),
            val_start=pd.Timestamp("2026-06-06"),
            val_end=pd.Timestamp("2026-06-15"),
        )
    ]
    feats = get_feature_list(["F0", "F1"], include_station_id=True)
    for arch in ("M2a", "M2b"):
        res = run_24h_cv(
            mixed,
            panel_d1,
            feats,
            folds,
            arch=arch,
            model_params={"n_jobs": 1, "min_child_samples": 20},
            max_estimators=80,
            early_stopping_rounds=15,
            extra_val_dfs={"day0": panel_d0},
            sample_weight_col="_sample_weight",
        )
        assert res["fold_mean_summary"]["acc_day_6f"] > 95.0
        assert res["overall_oof_summary"]["min_night_zero_pct"] == 100.0
        assert "day0" in res["extra_oof"]
        assert res["extra_oof"]["day0"]["overall_oof_summary"]["min_night_zero_pct"] == 100.0


def test_multibackend_cv_blend_and_registry_roundtrip(tmp_path):
    """验证 LightGBM / CatBoost / XGBoost 统一 CV、OOF 融合及生产模型注册表保存/加载往返一致。"""
    panel = _make_synthetic_panel(seed=23)
    folds = [
        FoldSpec(
            name="TestFold1",
            train_end=pd.Timestamp("2026-06-05"),
            val_start=pd.Timestamp("2026-06-06"),
            val_end=pd.Timestamp("2026-06-15"),
        )
    ]
    feats = get_feature_list(["F0", "F1"], include_station_id=True)

    res_lgb = run_24h_cv(
        panel,
        panel,
        feats,
        folds,
        arch="M3",
        backend="lgb",
        model_params={"n_jobs": 1, "min_child_samples": 20},
        max_estimators=80,
        early_stopping_rounds=15,
    )
    res_cb = run_24h_cv(
        panel,
        panel,
        feats,
        folds,
        arch="M3",
        backend="catboost",
        model_params={"depth": 4, "learning_rate": 0.08, "thread_count": 2},
        max_estimators=80,
        early_stopping_rounds=15,
    )
    res_xgb = run_24h_cv(
        panel,
        panel,
        feats,
        folds,
        arch="M3",
        backend="xgb",
        model_params={"max_depth": 4, "learning_rate": 0.08, "min_child_weight": 20, "n_jobs": 2},
        max_estimators=80,
        early_stopping_rounds=15,
    )
    for res in (res_lgb, res_cb, res_xgb):
        assert res["fold_mean_summary"]["acc_day_6f"] > 95.0
        assert res["overall_oof_summary"]["min_night_zero_pct"] == 100.0

    blend = evaluate_oof_blend([res_lgb["oof_df"], res_cb["oof_df"]], [0.5, 0.5])
    assert blend["fold_mean_summary"]["acc_day_6f"] > 95.0
    assert blend["overall_oof_summary"]["min_night_zero_pct"] == 100.0

    # 验证生产模型包（含多后端组件）保存与加载推理完全一致
    bundle = train_production_24h_model(
        panel,
        feats,
        train_end="2026-06-05",
        arch="M3",
        components=[
            {"name": "lgb", "backend": "lgb", "weight": 0.5, "params": {"n_jobs": 1, "min_child_samples": 20}},
            {"name": "cb", "backend": "catboost", "weight": 0.3, "params": {"depth": 4, "learning_rate": 0.08}},
            {"name": "xgb", "backend": "xgb", "weight": 0.2, "params": {"max_depth": 4, "learning_rate": 0.08, "min_child_weight": 20}},
        ],
        max_estimators=60,
        early_stopping_rounds=15,
    )
    va_slice = panel[panel["date"] >= "2026-06-06"].copy()
    _, pred_before = predict_24h_bundle(bundle, va_slice)
    reg_dir = save_model_24h_registry(bundle, tmp_path / "model_24h")
    reloaded = load_model_24h_registry(reg_dir)
    _, pred_after = predict_24h_bundle(reloaded, va_slice)
    assert pred_before is not None and pred_after is not None
    assert np.allclose(pred_before, pred_after, atol=1e-5)
    assert np.all(pred_after[va_slice["is_night"].to_numpy()] == 0.0)


def test_predict_24h_bundle_respects_issue_causal_cap_and_cross_midnight_helper():
    """回归测试（P1/P2）：predict_24h_bundle 优先使用 c_eff_issue_causal_kw，且跨午夜敏感度助手精确量化滞后。"""
    panel = _make_synthetic_panel(seed=31)
    feats = get_feature_list(["F0", "F1"], include_station_id=True)
    bundle = train_production_24h_model(
        panel,
        feats,
        train_end="2026-06-05",
        arch="M3",
        components=[{"name": "lgb", "backend": "lgb", "weight": 1.0, "params": {"n_jobs": 1, "min_child_samples": 20}}],
        max_estimators=50,
        early_stopping_rounds=10,
    )
    va = panel[panel["date"] >= "2026-06-06"].copy()
    yn, p_base = predict_24h_bundle(bundle, va)
    assert p_base is not None

    # 当传入 c_eff_issue_causal_kw（设为原值 0.5 倍）时，预测功率必须同步折半（未触碰削顶/上限）
    va_causal = va.copy()
    va_causal["c_eff_issue_causal_kw"] = va_causal["c_eff_channel_a_kw"] * 0.5
    _, p_half = predict_24h_bundle(bundle, va_causal)
    assert p_half is not None
    day_m = (~va["is_night"].to_numpy()) & (p_base > 1.0)
    assert np.allclose(p_half[day_m], p_base[day_m] * 0.5, rtol=1e-4)

    # 验证跨午夜评估助手：在 6 月 10 日构造容量跳变，使跨午夜 (<= d-2) 与同日 (<= d-1) 产生非零差异
    va["y_norm_pred"] = yn
    va["pred_kw"] = p_base
    daily_cap = (
        panel[["station_id", "date", "c_eff_channel_a_kw", "p_clip_channel_a_kw"]]
        .drop_duplicates()
        .assign(is_curtailment_regime_causal=False)
    )
    daily_cap.loc[daily_cap["date"] == pd.Timestamp("2026-06-09"), "c_eff_channel_a_kw"] *= 0.8
    cm = evaluate_24h_cross_midnight_capacity(va, daily_cap, n_expected_site_stations=4)
    assert np.isfinite(cm["delta_equal_acc_day_pp"])
    assert cm["delta_equal_acc_day_pp"] != 0.0
