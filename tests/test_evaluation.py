"""测试四步物理后处理夜间归零、双口径准确率与可配置分母、日级 Bootstrap 检验及 CV 划分。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from norak_solar.evaluation import (
    compute_station_metrics,
    evaluate_rolling_4h_buckets,
    get_monthly_blocked_folds,
    paired_daily_bootstrap,
    postprocess_power,
)


def test_postprocess_night_zero_and_clipping():
    """验证四步后处理：负值归零、限电削顶、1.15×铭牌硬上限以及夜间强制精确归零。"""
    p = postprocess_power(
        y_norm_pred=np.array([-0.1, 0.5, 0.8, 1.5, 0.4]),
        c_eff_kw=np.array([20.0, 20.0, 20.0, 30.0, 20.0]),
        p_clip_kw=np.array([34.5, 10.0, 10.0, 34.5, 34.5]),
        rated_kw=np.array([30.0, 30.0, 30.0, 30.0, 30.0]),
        solar_elevation=np.array([10.0, 20.0, 30.0, 45.0, -5.0]),
    )
    assert np.allclose(p, [0.0, 10.0, 10.0, 34.5, 0.0])
    assert p[-1] == 0.0


def test_dual_accuracy_and_configurable_denominator():
    """验证白天/全天双口径准确率的解析关系（1/sqrt(2)）以及 rated_kw / effective_kw 分母切换。"""
    # 2 个夜间精确归零点 + 2 个白天误差均为 +3 kW 的点 -> rmse_day=3.0, rmse_full=3/sqrt(2)
    ts = pd.date_range("2026-06-01 00:00", periods=4, freq="15min")
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "date": ts.normalize(),
            "station_id": "停车场北-5号光伏",
            "rated_kw": 30.0,
            "c_eff_channel_a_kw": 10.0,
            "p_clip_channel_a_kw": 34.5,
            "solar_elevation": [-10.0, -5.0, 30.0, 40.0],
            "active_power_kw": [0.0, 0.0, 5.0, 7.0],
            "pred_kw": [0.0, 0.0, 8.0, 10.0],
        }
    )
    m_rated = compute_station_metrics(df, denominator_mode="rated_kw")
    m_eff = compute_station_metrics(df, denominator_mode="effective_kw")

    assert m_rated["night_zero_pct"] == 100.0
    assert np.isclose(m_rated["acc_day_pct"], (1.0 - 3.0 / 30.0) * 100.0)
    assert np.isclose(m_rated["acc_full_pct"], (1.0 - (3.0 / np.sqrt(2.0)) / 30.0) * 100.0)
    assert np.isclose(m_eff["acc_day_pct"], (1.0 - 3.0 / 10.0) * 100.0)


def test_paired_daily_bootstrap_significance():
    """验证按日配对 Bootstrap 能准确检出显著更优的模型，且同模型对比增量为 0。"""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2026-06-01", periods=30, freq="D")
    rows = []
    for d in dates:
        for _ in range(10):
            y = 15.0 + rng.normal(0, 1.0)
            rows.append(
                {
                    "date": d,
                    "station_id": "停车场南-3号光伏",
                    "rated_kw": 30.0,
                    "c_eff_channel_a_kw": 21.0,
                    "p_clip_channel_a_kw": 34.5,
                    "solar_elevation": 40.0,
                    "active_power_kw": y,
                    "pred_a": y + rng.normal(0, 3.0),
                    "pred_b": y + rng.normal(0, 1.0),
                }
            )
    df = pd.DataFrame(rows)
    res = paired_daily_bootstrap(df, "pred_a", "pred_b", n_boot=300, seed=7)
    assert res["is_significant"] is True
    assert res["delta_acc_pp"] > 3.0

    same = paired_daily_bootstrap(df, "pred_a", "pred_a", n_boot=100, seed=7)
    assert np.isclose(same["delta_acc_pp"], 0.0)


def test_monthly_blocked_folds_and_rolling_4h_buckets():
    """验证按月留一阻塞 CV 的 ±3 天隔离带边界，以及 4h 滚动分桶评测结果随步长衰减。"""
    dates = pd.date_range("2026-01-01", "2026-03-31", freq="D")
    folds = get_monthly_blocked_folds(dates, embargo_days=3)
    assert len(folds) == 3
    feb = folds[1]
    assert feb["val_start"] == pd.Timestamp("2026-02-01")
    assert feb["embargo_start"] == pd.Timestamp("2026-01-29")
    assert feb["embargo_end"] == pd.Timestamp("2026-03-03")

    ts = pd.date_range("2026-06-01 10:00", periods=16, freq="15min")
    rdf = pd.DataFrame(
        {
            "timestamp": ts,
            "date": ts.normalize(),
            "station_id": "停车场南-3号光伏",
            "rated_kw": 30.0,
            "c_eff_channel_a_kw": 21.0,
            "p_clip_channel_a_kw": 34.5,
            "solar_elevation": 55.0,
            "horizon_h": np.arange(1, 17),
            "active_power_kw": 15.0,
            "pred_kw": 15.0 + np.linspace(0.5, 2.0, 16),
        }
    )
    b = evaluate_rolling_4h_buckets(rdf, "pred_kw", {"15min": [1, 1], "4h": [9, 16]})
    assert len(b) == 2
    assert b.loc[0, "equal_acc_day_pct"] > b.loc[1, "equal_acc_day_pct"]


def test_multi_horizon_site_aggregation_preserves_rated_kw_and_monotonicity():
    """回归测试（P0-2）：多步滚动分桶全厂汇总必须按 (issue_time, timestamp) 分组，严禁跨起报时刻合并造成虚高。"""
    # 构造 2 台站（30 + 120 = 150 kW）在连续 20 个时刻上的 16 步滚动预测；
    # 误差随步长 h 单调递增，且对奇偶 h 施加相反符号——若错误按 timestamp 跨步长求和会导致正负抵消与虚高！
    timestamps = pd.date_range("2026-06-01 09:00", periods=24, freq="15min")
    rows = []
    for st, rkw in [("停车场南-3号光伏", 30.0), ("楼顶-1号光伏", 120.0)]:
        for ts in timestamps:
            for h in range(1, 17):
                issue_time = ts - pd.Timedelta(minutes=15 * (h - 1))
                sign = 1.0 if (h % 2 == 1) else -1.0
                err = sign * (0.01 * h) * rkw
                rows.append(
                    {
                        "station_id": st,
                        "timestamp": ts,
                        "date": ts.normalize(),
                        "issue_time": issue_time,
                        "horizon_h": np.int16(h),
                        "rated_kw": rkw,
                        "c_eff_channel_a_kw": rkw * 0.8,
                        "p_clip_channel_a_kw": rkw * 1.15,
                        "solar_elevation": 55.0,
                        "active_power_kw": 0.5 * rkw,
                        "pred_kw": 0.5 * rkw + err,
                    }
                )
    rdf = pd.DataFrame(rows)
    buckets = {"15min": [1, 1], "1h": [1, 4], "2h": [5, 8], "4h": [9, 16], "all_4h": [1, 16]}
    res = evaluate_rolling_4h_buckets(rdf, "pred_kw", buckets, n_expected_site_stations=2)

    # 1) 每个 (issue_time, timestamp) 对都应保留为独立全厂样本（1h 有 4*24=96 条，而非 24 条）
    assert res.loc[res["bucket"] == "15min", "site_n_common_ts"].iloc[0] == 24.0
    assert res.loc[res["bucket"] == "1h", "site_n_common_ts"].iloc[0] == 96.0
    assert res.loc[res["bucket"] == "all_4h", "site_n_common_ts"].iloc[0] == 384.0

    # 2) 全厂白天准确率必须与解析值 (1 - rms(0.01*h)) * 100 精确一致，且随预见期严格单调递减
    expected_15m = (1.0 - 0.01) * 100.0
    expected_1h = (1.0 - float(np.sqrt(np.mean((0.01 * np.arange(1, 5)) ** 2)))) * 100.0
    expected_4h = (1.0 - float(np.sqrt(np.mean((0.01 * np.arange(9, 17)) ** 2)))) * 100.0
    assert np.isclose(res.loc[res["bucket"] == "15min", "site_acc_day_pct"].iloc[0], expected_15m, atol=1e-6)
    assert np.isclose(res.loc[res["bucket"] == "1h", "site_acc_day_pct"].iloc[0], expected_1h, atol=1e-6)
    assert np.isclose(res.loc[res["bucket"] == "4h", "site_acc_day_pct"].iloc[0], expected_4h, atol=1e-6)
    assert (
        res.loc[res["bucket"] == "15min", "site_acc_day_pct"].iloc[0]
        > res.loc[res["bucket"] == "1h", "site_acc_day_pct"].iloc[0]
        > res.loc[res["bucket"] == "2h", "site_acc_day_pct"].iloc[0]
        > res.loc[res["bucket"] == "4h", "site_acc_day_pct"].iloc[0]
    )

    # 3) 验证 paired_daily_bootstrap 在 effective_kw 模式下动态重采样可变分母无报错且保持精确点估计
    rdf_boot = rdf[rdf["horizon_h"] == 1].copy()
    rdf_boot["pred_b"] = rdf_boot["active_power_kw"] + 0.005 * rdf_boot["rated_kw"]
    boot_eff = paired_daily_bootstrap(rdf_boot, "pred_kw", "pred_b", denominator_mode="effective_kw", n_boot=50, seed=1)
    assert boot_eff["delta_acc_pp"] > 0.0
