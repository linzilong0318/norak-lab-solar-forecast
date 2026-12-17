# -*- coding: utf-8 -*-
"""内网三方天气接口协议、共享 TTL 缓存、陈旧降级与 1h->15m 物理对齐测试。"""
from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import requests

from src import config
from src.weather_align import build_aligned_weather_and_astro
from src.weather_client import WeatherClient, WeatherError


def _make_mock_weather_response(start: str, hours: int = 48) -> dict:
    idx = pd.date_range(start, periods=hours, freq="h")
    hrs = idx.hour.to_numpy()
    ssrd = np.where((hrs >= 7) & (hrs <= 17), 500.0 * np.sin(np.pi * (hrs - 6) / 12.0), 0.0)
    return {
        "latitude": config.SITE_LATITUDE,
        "longitude": config.SITE_LONGITUDE,
        "elevation": 5,
        "timezone": "Asia/Shanghai",
        "hourly": {
            "time": [t.strftime("%Y-%m-%d %H:%M:%S") for t in idx],
            "ssrd": [float(max(0.0, v)) for v in ssrd],
            "tcc": [0.25] * hours,
            "t2m": [18.5] * hours,
            "ws10m": [2.3] * hours,
        },
    }


def test_internal_http_payload_cache_and_stale_fallback(tmp_path: Path, monkeypatch):
    client = WeatherClient(cache_dir=tmp_path)
    issue_time = pd.Timestamp("2026-11-15 10:00:00")
    rcfg = dict(config.DEFAULT_REMOTE_CONFIG)
    rcfg["weather.cache_ttl_seconds"] = "1800"
    rcfg["weather.stale_max_seconds"] = "21600"

    captured_calls = []

    def fake_post(url, json=None, headers=None, timeout=None):
        captured_calls.append({"url": url, "json": json, "timeout": timeout})
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = _make_mock_weather_response("2026-11-15 04:00:00", hours=56)
        return resp

    monkeypatch.setattr("src.weather_client.requests.post", fake_post)

    # 第 1 次：命中三方接口并写缓存与历史日归档
    df1, diag1 = client.get_hourly_forecast(issue_time, rcfg)
    assert len(captured_calls) == 1
    assert captured_calls[0]["url"] == "http://10.20.200.210:8016/weather"
    body = captured_calls[0]["json"]
    assert "strat_time" in body and "end_time" in body
    assert body["hourly"] == ["ssrd", "tcc", "t2m", "ws10m"]
    assert diag1["cache_hit"] is False
    assert diag1["stale_used"] is False
    assert len(df1) >= 33

    # 第 2 次：TTL 内命中本地共享缓存，不触发 HTTP 请求
    df2, diag2 = client.get_hourly_forecast(issue_time, rcfg)
    assert len(captured_calls) == 1
    assert diag2["cache_hit"] is True
    assert diag2["stale_used"] is False
    assert len(df2) >= 33

    # 第 3 次：模拟缓存过期且三方接口断联 -> 触发陈旧缓存降级
    raw_cache = json.loads(client.cache_file.read_text(encoding="utf-8"))
    raw_cache["fetched_at"] = time.time() - 3600.0  # 超过 1800s TTL，但未超 21600s stale_max
    client.cache_file.write_text(json.dumps(raw_cache), encoding="utf-8")

    def failing_post(*args, **kwargs):
        raise requests.ConnectionError("intranet timeout")

    monkeypatch.setattr("src.weather_client.requests.post", failing_post)
    df3, diag3 = client.get_hourly_forecast(issue_time, rcfg)
    assert diag3["stale_used"] is True
    assert len(df3) >= 33

    # 第 4 次：陈旧缓存也超期 -> 抛出 WeatherError
    raw_cache["fetched_at"] = time.time() - 30000.0
    client.cache_file.write_text(json.dumps(raw_cache), encoding="utf-8")
    with pytest.raises(WeatherError):
        client.get_hourly_forecast(issue_time, rcfg)

    # 历史日归档可正常读回供 Channel A 结算
    hist = client.load_archived_day_hourly("2026-11-15")
    assert hist is not None and len(hist) >= 20


def test_weather_align_units_and_no_cross_night_leak():
    # 构造 48 小时测试气象（含开尔文 t2m 与 [0, 1) tcc）
    idx = pd.date_range("2026-11-15 00:00:00", periods=48, freq="h")
    hrs = idx.hour.to_numpy()
    ssrd = np.where((hrs >= 7) & (hrs <= 17), 550.0, 0.0)
    df_h = pd.DataFrame(
        {
            "ssrd": ssrd,
            "tcc": np.full(48, 0.4),
            "t2m": np.full(48, 293.15),  # K -> 20.0 °C
            "ws10m": np.full(48, 3.0),
        },
        index=idx,
    )
    aligned = build_aligned_weather_and_astro(
        df_h,
        pd.Timestamp("2026-11-15 04:00:00"),
        pd.Timestamp("2026-11-16 12:00:00"),
    )
    assert np.isclose(float(aligned["t2m_c"].median()), 20.0, atol=0.1)
    assert float(aligned["tcc"].max()) <= 1.0
    # 夜间辐射必须严格为 0
    night_rows = aligned[aligned["solar_elevation"] <= 0.0]
    assert (night_rows["ssrd_kt"] == 0.0).all()
