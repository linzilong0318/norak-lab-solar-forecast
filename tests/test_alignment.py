"""测试气象 1h->15min 相位对齐、Day-1 合并补缺、tcc-only 白名单、CSV 读写以及按日因果 10× 电流修复。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from norak_solar.capacity import fix_rooftop_10x_current_bug
from norak_solar.config import read_table, write_table
from norak_solar.weather import (
    align_hourly_weather_to_15min,
    build_day1_weather_hourly,
    build_master_grid,
    compute_astro_table,
)


def test_weather_alignment_recovers_clear_sky_phase_and_units():
    """验证 EC HRES 1h->15min 对齐能够精确还原晴空辐照相位、完成物理单位换算并过滤非白名单云量。"""
    grid = build_master_grid("2026-06-15 00:00:00", "2026-06-17 23:45:00")
    astro = compute_astro_table(grid, latitude=31.024458, longitude=121.154053)
    assert list(astro.columns) == ["solar_elevation", "solar_azimuth", "cs_ghi", "is_daytime_astro"]

    # 人工构造严格符合 EC/ERA5 前一小时均值口径 [H-1:00, H:00) 的逐小时辐照
    hourly_idx = pd.date_range("2026-06-15 00:00:00", "2026-06-18 01:00:00", freq="1h")
    cs_ext = compute_astro_table(
        build_master_grid("2026-06-14 23:00:00", "2026-06-18 01:45:00"),
        latitude=31.024458,
        longitude=121.154053,
    )["cs_ghi"]
    ssrd_h = cs_ext.rolling(4, min_periods=4).mean().shift(1).reindex(hourly_idx)

    hourly_df = pd.DataFrame(
        {
            "t2m": 298.15,       # 开尔文 298.15 K -> 应转换为 25.0 °C
            "sp": 101325.0,      # 帕斯卡 101325 Pa -> 应转换为 101.325 kPa
            "rh": 0.65,
            "ws10m": 3.5,
            "tcc": 0.10,
            "lcc": 0.05,         # 非白名单分层云量：绝不可渗入对齐结果
            "mcc": 0.05,
            "hcc": 0.05,
            "tp": 0.0,
            "sf": 0.0,
            "ssrd": ssrd_h.values,
        },
        index=hourly_idx,
    )

    aligned = align_hourly_weather_to_15min(hourly_df, astro)

    # 断言 1：商业版 tcc-only 白名单生效，分层云量与 direct/diffuse 均不存在
    for forbidden in ("lcc", "mcc", "hcc", "direct_radiation", "diffuse_radiation", "ssr_lin"):
        assert forbidden not in aligned.columns
    mid_day = aligned.loc["2026-06-16 00:00":"2026-06-16 23:45"]
    assert np.allclose(mid_day["t2m_c"].dropna(), 25.0, atol=1e-4)
    assert np.allclose(mid_day["sp_kpa"].dropna(), 101.325, atol=1e-3)

    # 断言 2：kt 插值精确还原 15 分钟晴空曲线，且夜间强制精确为 0
    cs_16 = astro.loc["2026-06-16 00:00":"2026-06-16 23:45", "cs_ghi"]
    assert mid_day["ssrd_kt"].corr(cs_16) > 0.9995
    assert (mid_day.loc[cs_16 <= 0.0, "ssrd_kt"] == 0.0).all()


def test_weather_alignment_preserves_missing_tail_nan():
    """验证天气序列末尾缺失段必须保留为 NaN 并标记 is_ec_ssrd_missing，严禁静默填 0。"""
    grid = build_master_grid("2026-06-15 00:00:00", "2026-06-17 23:45:00")
    astro = compute_astro_table(grid, latitude=31.024458, longitude=121.154053)
    hourly_idx = pd.date_range("2026-06-15 00:00:00", "2026-06-16 12:00:00", freq="1h")
    hourly_df = pd.DataFrame(
        {"t2m": 298.15, "sp": 101000.0, "rh": 0.5, "ws10m": 2.0, "tcc": 0.2, "tp": 0.0, "sf": 0.0, "ssrd": 300.0},
        index=hourly_idx,
    )
    aligned = align_hourly_weather_to_15min(hourly_df, astro)
    tail = aligned.loc["2026-06-17 00:00":"2026-06-17 23:45"]
    assert tail["ssrd_kt"].isna().all()
    assert tail["is_ec_ssrd_missing"].all()


def test_build_day1_weather_hourly_gap_fill_and_prepend(tmp_path):
    """验证合并后的 build_day1_weather_hourly 既能透明补缺又能按需拼接早期 0.25° 历史。"""
    idx_9 = pd.date_range("2025-10-01 00:00:00", periods=4, freq="1h", name="timestamp")
    idx_25 = pd.date_range("2025-09-30 22:00:00", periods=6, freq="1h", name="timestamp")
    d9 = pd.DataFrame(
        {"ssrd": [0.0, 100.0, 200.0, 300.0], "t2m": [290.0, np.nan, 292.0, 293.0], "tcc": [0.1, 0.2, 0.3, 0.4]},
        index=idx_9,
    )
    d25 = pd.DataFrame(
        {"ssrd": [0.0, 0.0, 0.0, 95.0, 195.0, 295.0], "t2m": [288.0, 289.0, 290.0, 291.0, 292.0, 293.0], "tcc": [0.5] * 6},
        index=idx_25,
    )
    p9 = write_table(d9, tmp_path / "d9.csv", index=True)
    p25 = write_table(d25, tmp_path / "d25.csv", index=True)

    only_9 = build_day1_weather_hourly(p9, p25, prepend_early_history=False)
    assert len(only_9) == 4
    assert np.isclose(only_9.loc[pd.Timestamp("2025-10-01 01:00:00"), "t2m"], 291.0)
    assert list(only_9["is_ifs025_fallback"]) == [False, True, False, False]

    full = build_day1_weather_hourly(p9, p25, prepend_early_history=True)
    assert len(full) == 6
    assert list(full["is_ifs025_fallback"]) == [True, True, False, True, False, False]


def test_fix_rooftop_10x_current_bug_causal_by_day():
    """验证按日因果 10× 电流修复：正常日不受影响、异常日整日÷10、且篡改未来日不影响历史日。"""
    idx = pd.DatetimeIndex(
        [
            "2026-04-22 11:00:00",
            "2026-04-22 12:00:00",
            "2026-04-23 11:00:00",
            "2026-04-23 12:00:00",
            "2026-04-24 12:00:00",
        ]
    )
    pv_i = pd.DataFrame({"PV1": [12.0, 15.0, 20.0, 140.0, 13.0]}, index=idx)
    fixed, audit = fix_rooftop_10x_current_bug(pv_i, threshold_a=25.0)
    assert audit is not None
    assert audit["affected_days"] == 1
    assert audit["bug_start_date"] == "2026-04-23"
    assert np.allclose(fixed["PV1"].values, [12.0, 15.0, 2.0, 14.0, 13.0])

    # 因果验证：将未来 04-24 改成 180A，不应改变 04-22 的结果
    pv_mut = pv_i.copy()
    pv_mut.loc["2026-04-24 12:00:00", "PV1"] = 180.0
    fixed_mut, _ = fix_rooftop_10x_current_bug(pv_mut, threshold_a=25.0)
    assert np.allclose(fixed.loc["2026-04-22", "PV1"].values, fixed_mut.loc["2026-04-22", "PV1"].values)


def test_csv_utf8_sig_roundtrip_preserves_chinese_and_datetimes(tmp_path):
    """验证统一 CSV 读写工具能够无损往返中文站点名、时间列与 DatetimeIndex。"""
    ts = pd.date_range("2026-06-01 08:00:00", periods=3, freq="15min")
    df = pd.DataFrame(
        {
            "station_id": ["楼顶-1号光伏", "停车场南-1号光伏", "停车场北-5号光伏"],
            "timestamp": ts,
            "date": ts.normalize(),
            "active_power_kw": [42.5, 10.2, 18.7],
        }
    )
    out_csv = tmp_path / "panel_sample.csv"
    write_table(df, out_csv)
    # 确认文件头含 UTF-8 BOM，确保 Excel 打开中文无乱码
    assert out_csv.read_bytes().startswith(b"\xef\xbb\xbf")

    loaded = read_table(out_csv)
    assert list(loaded["station_id"]) == ["楼顶-1号光伏", "停车场南-1号光伏", "停车场北-5号光伏"]
    assert pd.api.types.is_datetime64_any_dtype(loaded["timestamp"])
    assert pd.api.types.is_datetime64_any_dtype(loaded["date"])
    assert np.allclose(loaded["active_power_kw"].to_numpy(), [42.5, 10.2, 18.7])

    # 验证带时间索引表的保存与恢复
    idx_df = pd.DataFrame({"ssrd_kt": [100.0, 200.0, 300.0]}, index=pd.DatetimeIndex(ts, name="timestamp"))
    idx_csv = tmp_path / "weather_sample.csv"
    write_table(idx_df, idx_csv, index=True)
    loaded_idx = read_table(idx_csv, index_col="timestamp")
    assert isinstance(loaded_idx.index, pd.DatetimeIndex)
    assert loaded_idx.index.equals(idx_df.index)


def test_weather_alignment_blocks_overnight_kt_cross_day_leak():
    """回归测试（P0-3）：篡改次日全天辐照不得通过 kt_h 跨夜线性插值泄漏并改变前一日日落 ssrd_kt。"""
    grid = build_master_grid("2026-06-15 00:00:00", "2026-06-16 23:45:00")
    astro = compute_astro_table(grid, latitude=31.024458, longitude=121.154053)
    hourly_idx = pd.date_range("2026-06-15 00:00:00", "2026-06-17 01:00:00", freq="1h")
    cs_ext = compute_astro_table(
        build_master_grid("2026-06-14 23:00:00", "2026-06-17 01:45:00"),
        latitude=31.024458,
        longitude=121.154053,
    )["cs_ghi"]
    ssrd_h = cs_ext.rolling(4, min_periods=4).mean().shift(1).reindex(hourly_idx)

    base_h = pd.DataFrame(
        {"t2m": 298.15, "sp": 101325.0, "rh": 0.6, "ws10m": 3.0, "tcc": 0.1, "tp": 0.0, "sf": 0.0, "ssrd": ssrd_h.values},
        index=hourly_idx,
    )
    mut_h = base_h.copy()
    # 将次日 06-16 全部辐照置零（模拟极端阴雨日）
    mut_h.loc["2026-06-16 00:00":"2026-06-17 00:00", "ssrd"] = 0.0

    al_base = align_hourly_weather_to_15min(base_h, astro)
    al_mut = align_hourly_weather_to_15min(mut_h, astro)

    day1_sunset = slice("2026-06-15 16:00:00", "2026-06-15 20:00:00")
    np.testing.assert_allclose(
        al_base.loc[day1_sunset, "ssrd_kt"].to_numpy(),
        al_mut.loc[day1_sunset, "ssrd_kt"].to_numpy(),
        atol=0.0,
        rtol=0.0,
    )
    # 全 06-15 日内所有 96 个 15min 点必须逐比特一致
    np.testing.assert_allclose(
        al_base.loc["2026-06-15", "ssrd_kt"].to_numpy(),
        al_mut.loc["2026-06-15", "ssrd_kt"].to_numpy(),
        atol=0.0,
        rtol=0.0,
    )
