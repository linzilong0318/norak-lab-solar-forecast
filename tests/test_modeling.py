"""测试纯时序内层早停划分、24h 模型 M1/M3 交叉验证引擎及多折不等长 OOF 置换重要性。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from norak_solar.evaluation import FoldSpec
from norak_solar.features import add_24h_static_and_context_features, get_feature_list
from norak_solar.modeling import compute_oof_permutation_importance, make_temporal_inner_split, run_24h_cv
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
    feats = get_feature_list(["F0", "F1a"], include_station_id=True)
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
