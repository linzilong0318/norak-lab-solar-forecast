# -*- coding: utf-8 -*-
"""诺雅克光伏发电预测 —— FastAPI 推理服务（24h 短期 + 4h 超短期双接口）。

接口清单（路由前缀由 ``ALGORITHM_PREFIX`` 控制，默认 ``/algorithm``）：
* ``GET  /algorithm/health``     健康检查（模型、Nacos、天气源与 Channel A 状态）
* ``POST /algorithm/infer/24h``  单设备 24 小时短期预测（96 步，原生 LightGBM）
* ``POST /algorithm/infer/4h``   单设备 4 小时超短期预测（16 步，24h 基座 + U2 残差精修）

请求体::

    {
        "properties": {"deviceID": "673951f7816a2339b5d45333"},
        "feats": [
            {"ts": 1794707100000, "active_power": 48.2, "status": "并网", "pv1_i": 8.1, ...}
        ]
    }

响应（HTTP 状态码恒为 200，5 位成功码 ``00000``，``ts`` 为 13 位毫秒时间戳）::

    {
        "success": true,
        "status": "UP",
        "code": "00000",
        "message": "",
        "data": [{"val": 52.341, "ts": 1794708000000}, ...]
    }

启动::

    python -m src.service_solar_forecast
"""
from __future__ import annotations

import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src import config
    from src.logging_setup import setup_logging
else:
    from . import config
    from .logging_setup import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

from src.capacity_tracker import CapacityTracker, parse_feats_to_records  # noqa: E402
from src.inference_24h import Solar24hPredictor  # noqa: E402
from src.inference_4h import Solar4hU2Predictor  # noqa: E402
from src.inference_base import derive_issue_and_obs_time  # noqa: E402
from src.nacos_client import registry  # noqa: E402
from src.weather_client import WeatherClient, WeatherError  # noqa: E402

_state: Dict[str, Any] = {
    "predictor_24h": None,
    "predictor_4h": None,
    "capacity_tracker": None,
    "weather_client": None,
    "error": None,
    "nacos_error": None,
}


def _load_models() -> None:
    """加载 24h 原生 LightGBM 模型、4h U2 参数与本地缓存管理器，失败不阻塞启动。"""
    try:
        p24 = Solar24hPredictor()
        p4 = Solar4hU2Predictor(predictor_24h=p24)
        tracker = CapacityTracker()
        w_client = WeatherClient()

        _state["predictor_24h"] = p24
        _state["predictor_4h"] = p4
        _state["capacity_tracker"] = tracker
        _state["weather_client"] = w_client
        _state["error"] = None
        logger.info(
            "光伏预测模型加载完成：24h=%s(%d棵树, train_end=%s) | 4h=U2(alpha=%.4f, tau=%.2f, taper_h=%s)",
            p24.model_path.name,
            p24.num_trees,
            p24.train_end,
            p4.alpha,
            p4.tau_steps,
            p4.tail_taper_start_h,
        )
    except Exception as exc:
        _state["predictor_24h"] = None
        _state["predictor_4h"] = None
        _state["error"] = str(exc)
        logger.exception("光伏预测模型加载失败")


def _on_remote_config_change(new_config: Dict[str, str]) -> None:
    """Nacos 配置热更新回调（天气地址、时间对齐、测点映射与容量覆盖均实时生效）。"""
    logger.info(
        "业务配置已热更新：weather.provider=%s weather.url=%s ts_alignment=%s",
        new_config.get("weather.provider"),
        new_config.get("weather.url"),
        new_config.get("forecast.ts_alignment"),
    )


# ---------------------------------------------------------------------------
# 请求 / 响应模型（严格匹配业务方协议）
# ---------------------------------------------------------------------------
class RequestProperties(BaseModel):
    """设备静态属性字典（必含 deviceID，兼容额外扩展属性）。"""

    model_config = ConfigDict(extra="allow")

    deviceID: Union[str, int] = Field(
        ...,
        description="逆变器设备 ID（支持数字映射、24 位 device_id 或中文站点名）",
    )


class FeatPoint(BaseModel):
    """单个历史测点时间切片（必含 13 位毫秒时间戳 ts，其余为动态遥测测点）。"""

    model_config = ConfigDict(extra="allow")

    ts: int = Field(..., description="13 位 Unix 毫秒时间戳")


class InferRequest(BaseModel):
    """推理请求体：``{"properties": {"deviceID": ...}, "feats": [...]}``。"""

    properties: RequestProperties = Field(..., description="设备属性（含 deviceID）")
    feats: List[FeatPoint] = Field(..., min_length=1, description="单设备历史测点时间列表")


def biz_success(data: Any) -> Dict[str, Any]:
    """统一成功业务信封（5 位成功码 00000）。"""
    return {"success": True, "status": "UP", "code": "00000", "message": "", "data": data}


def biz_failure(code: str, message: str) -> Dict[str, Any]:
    """统一失败业务信封（HTTP 仍恒为 200）。"""
    return {"success": False, "status": "DOWN", "code": code, "message": message, "data": None}


# ---------------------------------------------------------------------------
# FastAPI 应用与生命周期（严格遵循模板顺序）
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动顺序：Nacos 初始化(含密文密码解密) -> 热更新监听 -> 服务注册 -> 加载模型；退出反注册。"""
    try:
        registry.init()
        registry.add_listener(_on_remote_config_change)
        registry.register()
        _state["nacos_error"] = None
    except Exception as exc:
        _state["nacos_error"] = str(exc)
        logger.exception("Nacos 初始化/注册失败")

    _load_models()

    yield

    registry.deregister()
    _state["predictor_24h"] = None
    _state["predictor_4h"] = None


app = FastAPI(title="诺雅克光伏发电预测推理服务", version="1.0.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """将 Pydantic 校验异常统一包装为 HTTP 200 + 业务错误码 10004。"""
    msg = "; ".join(f"{'.'.join(str(p) for p in e.get('loc', ()))}: {e.get('msg', '')}" for e in exc.errors())
    logger.warning("请求体参数校验失败 [%s]：%s", request.url.path, msg)
    return JSONResponse(status_code=200, content=biz_failure("10004", f"输入参数校验失败：{msg}"))


@app.get(f"{config.ALGORITHM_PREFIX}/health")
def health() -> Dict[str, Any]:
    """健康检查：返回模型、Nacos、天气源与 Channel A 容量缓存状态。"""
    p24: Solar24hPredictor | None = _state.get("predictor_24h")
    p4: Solar4hU2Predictor | None = _state.get("predictor_4h")
    tracker: CapacityTracker | None = _state.get("capacity_tracker")
    rcfg = registry.get_remote_config()

    payload: Dict[str, Any] = {
        "service": config.SERVICE_NAME,
        "model_loaded": (p24 is not None) and (p4 is not None),
        "model_24h_trees": p24.num_trees if p24 else 0,
        "model_24h_train_end": p24.train_end if p24 else None,
        "model_4h_mode": "u2" if p4 else None,
        "model_4h_u2_alpha": round(p4.alpha, 6) if p4 else None,
        "model_4h_u2_tau_steps": round(p4.tau_steps, 4) if p4 else None,
        "horizon_steps_24h": config.HORIZON_STEPS_24H,
        "horizon_steps_4h": config.HORIZON_STEPS_4H,
        "weather_provider": rcfg.get("weather.provider"),
        "ts_alignment": rcfg.get("forecast.ts_alignment"),
        "nacos_registered": registry.registered,
        "allow_local_without_nacos": config.ALLOW_LOCAL_WITHOUT_NACOS,
    }
    if tracker is not None:
        payload["capacity_cache"] = tracker.get_summary_status()
    if _state.get("error"):
        payload["model_error"] = _state["error"]
    if _state.get("nacos_error"):
        payload["nacos_error"] = _state["nacos_error"]
    return biz_success(payload)


def _check_ready() -> Dict[str, Any] | None:
    if _state.get("predictor_24h") is None or _state.get("predictor_4h") is None:
        return biz_failure("10001", f"模型未加载：{_state.get('error')}")
    if registry.client is None and not config.ALLOW_LOCAL_WITHOUT_NACOS:
        return biz_failure("10002", f"Nacos 不可用：{_state.get('nacos_error')}")
    return None


def _run_inference(req: InferRequest, mode: str) -> Dict[str, Any]:
    err_resp = _check_ready()
    if err_resp is not None:
        return err_resp

    t_start = time.perf_counter()
    rcfg = registry.get_remote_config()
    p24: Solar24hPredictor = _state["predictor_24h"]
    p4: Solar4hU2Predictor = _state["predictor_4h"]
    tracker: CapacityTracker = _state["capacity_tracker"]
    w_client: WeatherClient = _state["weather_client"]

    # 1. 解析设备身份与历史测点，推导起报时刻与观测时刻
    try:
        station_meta = config.resolve_station_meta(req.properties.deviceID, rcfg)
        raw_feats = [pt.model_dump() for pt in req.feats]
        parsed_records = parse_feats_to_records(raw_feats, rcfg)
        issue_time, obs_time = derive_issue_and_obs_time(
            parsed_records,
            ts_alignment=rcfg.get("forecast.ts_alignment", "left"),
        )
    except ValueError as exc:
        logger.warning("[%s] 输入校验失败 deviceID=%s：%s", mode, req.properties.deviceID, exc)
        return biz_failure("10004", f"输入参数校验失败：{exc}")

    # 2. 写入单机每日遥测记账本（按 ts 去重）并触发昨日 Channel A 因果结算
    try:
        ret_days = int(rcfg.get("cache.telemetry_retention_days", "14"))
        tracker.append_telemetry(station_meta["device_id"], parsed_records, retention_days=ret_days)
        c_eff_kw, p_clip_kw, cap_diag = tracker.get_causal_capacity(
            station_meta=station_meta,
            issue_time=issue_time,
            weather_client=w_client,
            remote_config=rcfg,
        )
    except Exception as exc:
        logger.exception("[%s] Channel A 容量状态处理失败 station=%s", mode, station_meta["station_id"])
        return biz_failure("10500", f"推理失败：{exc}")

    # 3. 内部拉取三方天气预报（带共享本地缓存与陈旧降级）
    try:
        hourly_weather, weather_diag = w_client.get_hourly_forecast(issue_time, rcfg)
    except WeatherError as exc:
        logger.warning("[%s] 获取三方天气预报失败 station=%s：%s", mode, station_meta["station_id"], exc)
        return biz_failure("10003", f"获取天气预报失败：{exc}")

    # 4. 执行 24h 或 4h 推理
    try:
        if mode == "24h":
            is_roof = station_meta["station_id"] in config.ROOFTOP_REFERENCE_STATIONS
            result, pred_df = p24.predict_24h(
                station_meta=station_meta,
                issue_time=issue_time,
                obs_time=obs_time,
                hourly_weather=hourly_weather,
                c_eff_kw=c_eff_kw,
                p_clip_kw=p_clip_kw,
                include_obs_for_cache=is_roof,
            )
            # 楼顶机调用 /24h 时顺手刷新楼顶天空公告板，提升停车场 /4h 借力覆盖率
            if is_roof and len(pred_df) > 0:
                obs_row = pred_df.iloc[0]
                obs_elev = float(obs_row["solar_elevation"])
                obs_cs = float(obs_row["cs_ghi"])
                obs_t2m = float(obs_row["t2m_c"]) if np.isfinite(obs_row["t2m_c"]) else 25.0
                obs_y_base = float(obs_row["y_norm_24h"])
                obs_tel = tracker.extract_obs_slot_telemetry(
                    station_meta, parsed_records, obs_time, obs_t2m, obs_elev
                )
                p_obs = obs_tel["active_power_kw"]
                p_norm_obs = (p_obs / max(c_eff_kw, 1e-6)) if p_obs is not None else None
                obs_valid = (
                    p_obs is not None
                    and p_obs > config.OBS_MIN_POWER_KW
                    and obs_elev >= config.OBS_MIN_ELEVATION_DEG
                    and obs_cs >= config.OBS_MIN_CS_GHI
                    and p_norm_obs is not None
                    and p_norm_obs <= config.OBS_MAX_POWER_NORM
                    and (not obs_tel["is_fault_status"])
                    and np.isfinite(obs_y_base)
                )
                self_resid = float(p_norm_obs - obs_y_base) if (obs_valid and p_norm_obs is not None) else None
                ret_h = int(rcfg.get("cache.rooftop_ref_retention_hours", "4"))
                tracker.update_rooftop_sky_ref(obs_time, station_meta["station_id"], self_resid, obs_valid, ret_h)
        else:
            result = p4.predict_4h(
                station_meta=station_meta,
                issue_time=issue_time,
                obs_time=obs_time,
                hourly_weather=hourly_weather,
                parsed_records=parsed_records,
                c_eff_kw=c_eff_kw,
                p_clip_kw=p_clip_kw,
                capacity_tracker=tracker,
                remote_config=rcfg,
            )
    except Exception as exc:
        logger.exception("[%s] 模型推理异常 station=%s", mode, station_meta["station_id"])
        return biz_failure("10500", f"推理失败：{exc}")

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    diag = result.diagnostics
    if mode == "24h":
        logger.info(
            "[infer/24h] station=%s(deviceID=%s) feats=%d issue=%s obs=%s | "
            "cap: c_eff=%.2fkW p_clip=%.2fkW curt=%s settled=%s | "
            "weather: provider=%s cache_hit=%s stale=%s | "
            "out: steps=%d min=%.3f max=%.3f mean=%.3f night0=%s | 耗时=%.1fms",
            station_meta["station_id"],
            req.properties.deviceID,
            len(parsed_records),
            issue_time.strftime("%Y-%m-%d %H:%M:%S"),
            obs_time.strftime("%Y-%m-%d %H:%M:%S"),
            c_eff_kw,
            p_clip_kw,
            cap_diag["is_curtailment_regime"],
            cap_diag["last_settled_date"],
            weather_diag.get("provider"),
            weather_diag.get("cache_hit"),
            weather_diag.get("stale_used"),
            diag["steps"],
            diag["min_kw"],
            diag["max_kw"],
            diag["mean_kw"],
            diag["night_zeros"],
            elapsed_ms,
        )
    else:
        logger.info(
            "[infer/4h] station=%s(deviceID=%s) feats=%d issue=%s obs=%s | "
            "cap: c_eff=%.2fkW p_clip=%.2fkW curt=%s settled=%s | "
            "obs_t0: n=%d P=%s V25C=%s curt=%s fault=%s valid=%s resid=%s | "
            "U2: rt_source=%s roof_cnt=%d roof_med=%s delta(h1=%s,h16=%s) | "
            "weather: provider=%s cache_hit=%s stale=%s | "
            "out: steps=%d min=%.3f max=%.3f mean=%.3f night0=%s | 耗时=%.1fms",
            station_meta["station_id"],
            req.properties.deviceID,
            len(parsed_records),
            issue_time.strftime("%Y-%m-%d %H:%M:%S"),
            obs_time.strftime("%Y-%m-%d %H:%M:%S"),
            c_eff_kw,
            p_clip_kw,
            cap_diag["is_curtailment_regime"],
            cap_diag["last_settled_date"],
            diag["obs_samples"],
            diag["obs_power_kw"],
            diag["obs_pv_max_v_25c"],
            diag["obs_is_curtailed"],
            diag["obs_is_fault"],
            diag["self_valid"],
            diag["self_resid"],
            diag["rt_source"],
            diag["rooftop_ref_cnt"],
            diag["rooftop_ref_med"],
            diag["delta_h1"],
            diag["delta_h16"],
            weather_diag.get("provider"),
            weather_diag.get("cache_hit"),
            weather_diag.get("stale_used"),
            diag["steps"],
            diag["min_kw"],
            diag["max_kw"],
            diag["mean_kw"],
            diag["night_zeros"],
            elapsed_ms,
        )

    return biz_success(result.to_data_list())


@app.post(f"{config.ALGORITHM_PREFIX}/infer/24h")
def infer_24h(req: InferRequest) -> Dict[str, Any]:
    """24 小时短期预测接口（未来 96 个 15 分钟步）。"""
    return _run_inference(req, mode="24h")


@app.post(f"{config.ALGORITHM_PREFIX}/infer/4h")
def infer_4h(req: InferRequest) -> Dict[str, Any]:
    """4 小时超短期预测接口（未来 16 个 15 分钟步，U2 残差精修 + 余弦零跳变收尾）。"""
    return _run_inference(req, mode="4h")


def main() -> None:
    import uvicorn

    uvicorn.run(
        app,
        host=config.SERVICE_HOST,
        port=config.SERVICE_PORT,
        log_config=None,
    )


if __name__ == "__main__":
    main()
