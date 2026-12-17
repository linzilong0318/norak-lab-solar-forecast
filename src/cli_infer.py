# -*- coding: utf-8 -*-
"""命令行本地推理脚本（支持单次 24h / 4h 推理与模型加载自检）。

示例::

    # 1. 模型加载与基础自检
    python -m src.cli_infer self-check

    # 2. 使用本地 JSON 请求文件执行 24h 或 4h 推理（可选指定离线气象 CSV）
    python -m src.cli_infer predict --mode 24h --input inference_input.json --weather-csv weather.csv
    python -m src.cli_infer predict --mode 4h  --input inference_input.json --weather-csv weather.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.capacity_tracker import CapacityTracker, parse_feats_to_records
from src.inference_24h import Solar24hPredictor
from src.inference_4h import Solar4hU2Predictor
from src.inference_base import derive_issue_and_obs_time
from src.logging_setup import setup_logging
from src.weather_client import WeatherClient


def cmd_self_check(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    p24 = Solar24hPredictor()
    p4 = Solar4hU2Predictor(predictor_24h=p24)
    tracker = CapacityTracker()
    elapsed = (time.perf_counter() - t0) * 1000.0
    summary = {
        "status": "OK",
        "model_24h_file": str(p24.model_path),
        "model_24h_trees": p24.num_trees,
        "model_24h_train_end": p24.train_end,
        "model_4h_mode": "u2",
        "u2_alpha": p4.alpha,
        "u2_tau_steps": p4.tau_steps,
        "tail_taper_start_h": p4.tail_taper_start_h,
        "capacity_cache": tracker.get_summary_status(),
        "load_ms": round(elapsed, 2),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    payload: Dict[str, Any] = json.loads(Path(args.input).read_text(encoding="utf-8"))
    rcfg = dict(config.DEFAULT_REMOTE_CONFIG)
    if args.weather_csv:
        rcfg["weather.provider"] = "local_csv"
        rcfg["weather.local_csv_path"] = str(Path(args.weather_csv).resolve())
    if args.weather_url:
        rcfg["weather.provider"] = "internal_http"
        rcfg["weather.url"] = args.weather_url
    if args.ts_alignment:
        rcfg["forecast.ts_alignment"] = args.ts_alignment

    props = payload.get("properties") or {}
    feats = payload.get("feats") or []
    station_meta = config.resolve_station_meta(props.get("deviceID"), rcfg)
    parsed = parse_feats_to_records(feats, rcfg)
    issue_time, obs_time = derive_issue_and_obs_time(parsed, rcfg.get("forecast.ts_alignment", "left"))

    cache_dir = Path(args.cache_dir) if args.cache_dir else config.CACHE_DIR
    p24 = Solar24hPredictor()
    p4 = Solar4hU2Predictor(predictor_24h=p24)
    tracker = CapacityTracker(cache_dir=cache_dir)
    w_client = WeatherClient(cache_dir=cache_dir)

    tracker.append_telemetry(station_meta["device_id"], parsed)
    c_eff, p_clip, _ = tracker.get_causal_capacity(station_meta, issue_time, w_client, rcfg)
    hourly_weather, _ = w_client.get_hourly_forecast(issue_time, rcfg)

    if args.mode == "24h":
        res, _ = p24.predict_24h(station_meta, issue_time, obs_time, hourly_weather, c_eff, p_clip)
    else:
        res = p4.predict_4h(station_meta, issue_time, obs_time, hourly_weather, parsed, c_eff, p_clip, tracker, rcfg)

    out_envelope = {
        "success": True,
        "status": "UP",
        "code": "00000",
        "message": "",
        "data": res.to_data_list(),
    }
    text = json.dumps(out_envelope, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"已写入预测结果：{args.output}（共 {len(res.points)} 步）")
    else:
        print(text)
    return 0


def main() -> int:
    setup_logging()
    parser = argparse.ArgumentParser(description="诺雅克光伏发电预测命令行推理工具")
    sub = parser.add_subparsers(dest="command", required=True)

    p_chk = sub.add_parser("self-check", help="检查模型权重与 Channel A 初始快照加载正常")
    p_chk.set_defaults(func=cmd_self_check)

    p_pred = sub.add_parser("predict", help="读取 JSON 请求体执行 24h 或 4h 推理")
    p_pred.add_argument("--mode", choices=("24h", "4h"), default="4h", help="推理模式：24h(96步) 或 4h(16步)")
    p_pred.add_argument("--input", required=True, help="请求 JSON 文件路径（如 inference_input.json）")
    p_pred.add_argument("--output", default=None, help="可选：输出 JSON 文件路径")
    p_pred.add_argument("--weather-csv", default=None, help="可选：离线小时级气象 CSV 路径")
    p_pred.add_argument("--weather-url", default=None, help="可选：覆盖内网天气接口 URL")
    p_pred.add_argument("--ts-alignment", choices=("left", "right"), default=None, help="输入 ts 对齐模式")
    p_pred.add_argument("--cache-dir", default=None, help="可选：自定义缓存目录")
    p_pred.set_defaults(func=cmd_predict)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
