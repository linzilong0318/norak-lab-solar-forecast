# -*- coding: utf-8 -*-
"""FastAPI 双接口（/health、/infer/24h、/infer/4h）协议、信封与错误码端到端测试。"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from src import config
from src import service_solar_forecast as svc
from src.capacity_tracker import CapacityTracker, shanghai_to_ts_ms
from src.inference_24h import Solar24hPredictor
from src.inference_4h import Solar4hU2Predictor
from src.weather_client import WeatherClient, WeatherError

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "holdout_golden_sample.json"


def _setup_test_service(tmp_path: Path, monkeypatch, allow_no_nacos: bool = True):
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

    # 屏蔽真实 Nacos 网络连接，使用干净临时缓存
    monkeypatch.setattr(config, "ALLOW_LOCAL_WITHOUT_NACOS", allow_no_nacos)
    monkeypatch.setattr(svc.registry, "client", None)
    monkeypatch.setattr(svc.registry, "registered", False)
    monkeypatch.setattr(
        svc.registry,
        "_config",
        {
            **config.DEFAULT_REMOTE_CONFIG,
            "device.id_map.1": "楼顶-1号光伏",
            "device.id_map.2": "停车场南-1号光伏",
        },
    )
    monkeypatch.setattr(svc.registry, "init", lambda: None)
    monkeypatch.setattr(svc.registry, "register", lambda: None)
    monkeypatch.setattr(svc.registry, "deregister", lambda: None)

    # 拦截三方天气 POST 返回黄金样例气象
    def fake_post(url, json=None, headers=None, timeout=None):
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {"hourly": fixture["weather_hourly"]}
        return resp

    monkeypatch.setattr("src.weather_client.requests.post", fake_post)

    # 重置模型与临时缓存目录
    def fake_load():
        p24 = Solar24hPredictor()
        p4 = Solar4hU2Predictor(predictor_24h=p24)
        svc._state["predictor_24h"] = p24
        svc._state["predictor_4h"] = p4
        svc._state["capacity_tracker"] = CapacityTracker(cache_dir=tmp_path)
        svc._state["weather_client"] = WeatherClient(cache_dir=tmp_path)
        svc._state["error"] = None

    monkeypatch.setattr(svc, "_load_models", fake_load)
    return fixture


def test_health_and_dual_infer_endpoints(tmp_path: Path, monkeypatch):
    fixture = _setup_test_service(tmp_path, monkeypatch, allow_no_nacos=True)
    obs_ms = shanghai_to_ts_ms(fixture["obs_time"])
    issue_ms = shanghai_to_ts_ms(fixture["issue_time"])

    with TestClient(svc.app) as client:
        # 1. GET /algorithm/health
        r_h = client.get("/algorithm/health")
        assert r_h.status_code == 200
        bh = r_h.json()
        assert bh["success"] is True
        assert bh["status"] == "UP"
        assert bh["code"] == "00000"
        assert bh["data"]["service"] == "norak_solar_forecast"
        assert bh["data"]["model_loaded"] is True
        assert bh["data"]["model_4h_mode"] == "u2"

        # 2. POST /algorithm/infer/24h（使用数字 deviceID=1，通过 Nacos device.id_map.1 映射楼顶-1号）
        r1_case = fixture["stations"]["楼顶-1号光伏"]
        req_body = {
            "properties": {"deviceID": 1},
            "feats": [{"ts": obs_ms, "active_power": r1_case["obs_active_power_kw"], "status": "并网"}],
        }
        r_24 = client.post("/algorithm/infer/24h", json=req_body)
        assert r_24.status_code == 200
        b24 = r_24.json()
        assert b24["success"] is True
        assert b24["status"] == "UP"
        assert b24["code"] == "00000"
        assert b24["message"] == ""
        assert isinstance(b24["data"], list) and len(b24["data"]) == 96
        # 严格校验每条仅含 val 与 ts（13 位毫秒时间戳，步长 900_000 ms）
        assert set(b24["data"][0].keys()) == {"val", "ts"}
        assert b24["data"][0]["ts"] == issue_ms
        assert b24["data"][1]["ts"] - b24["data"][0]["ts"] == 900_000
        assert all(item["val"] >= 0.0 for item in b24["data"])

        # 3. POST /algorithm/infer/4h（楼顶-1号，16 步，且第 16 步精确收敛到 24h 第 16 步）
        r_4 = client.post("/algorithm/infer/4h", json=req_body)
        assert r_4.status_code == 200
        b4 = r_4.json()
        assert b4["success"] is True and b4["code"] == "00000"
        assert len(b4["data"]) == 16
        assert b4["data"][0]["ts"] == issue_ms
        assert b4["data"][15]["ts"] == b24["data"][15]["ts"]
        assert abs(b4["data"][15]["val"] - b24["data"][15]["val"]) <= 1e-3

        # 4. POST /algorithm/infer/4h（南-1 使用 24 位 device_id，且因前序楼顶-1 已写公告板可顺畅推理）
        s1_case = fixture["stations"]["停车场南-1号光伏"]
        req_s1 = {
            "properties": {"deviceID": s1_case["device_id"]},
            "feats": [
                {
                    "ts": obs_ms,
                    "active_power": s1_case["obs_active_power_kw"],
                    "pv1_v": s1_case["obs_pv_max_v"],
                    "pv2_v": s1_case["obs_pv_max_v"],
                    "status": "并网",
                }
            ],
        }
        r_s1 = client.post("/algorithm/infer/4h", json=req_s1)
        assert r_s1.status_code == 200
        bs1 = r_s1.json()
        assert bs1["success"] is True and bs1["code"] == "00000"
        assert len(bs1["data"]) == 16


def test_error_codes_and_http_200_envelope(tmp_path: Path, monkeypatch):
    fixture = _setup_test_service(tmp_path, monkeypatch, allow_no_nacos=False)
    obs_ms = shanghai_to_ts_ms(fixture["obs_time"])

    with TestClient(svc.app) as client:
        # 10002：生产默认无 Nacos 强校验
        r_nacos = client.post(
            "/algorithm/infer/24h",
            json={"properties": {"deviceID": 1}, "feats": [{"ts": obs_ms}]},
        )
        assert r_nacos.status_code == 200
        assert r_nacos.json()["code"] == "10002"
        assert r_nacos.json()["status"] == "DOWN"
        assert r_nacos.json()["success"] is False

        # 打开本地放行开关测试其他错误码
        monkeypatch.setattr(config, "ALLOW_LOCAL_WITHOUT_NACOS", True)

        # 10004：缺少 properties.deviceID 或未知 deviceID（均返回 HTTP 200 业务信封）
        r_bad_schema = client.post("/algorithm/infer/24h", json={"feats": []})
        assert r_bad_schema.status_code == 200
        assert r_bad_schema.json()["code"] == "10004"

        r_bad_dev = client.post(
            "/algorithm/infer/4h",
            json={"properties": {"deviceID": "unknown_999"}, "feats": [{"ts": obs_ms}]},
        )
        assert r_bad_dev.status_code == 200
        assert r_bad_dev.json()["code"] == "10004"

        # 10003：天气接口失败
        def boom_weather(*args, **kwargs):
            raise WeatherError("模拟内网天气超时")

        monkeypatch.setattr(svc._state["weather_client"], "get_hourly_forecast", boom_weather)
        r_w = client.post(
            "/algorithm/infer/24h",
            json={"properties": {"deviceID": 1}, "feats": [{"ts": obs_ms}]},
        )
        assert r_w.status_code == 200
        assert r_w.json()["code"] == "10003"

        # 10001：模型未加载
        svc._state["predictor_24h"] = None
        r_m = client.post(
            "/algorithm/infer/24h",
            json={"properties": {"deviceID": 1}, "feats": [{"ts": obs_ms}]},
        )
        assert r_m.status_code == 200
        assert r_m.json()["code"] == "10001"
