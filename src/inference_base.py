# -*- coding: utf-8 -*-
"""光伏发电预测推理公共基座：结果结构、起报时刻推导与预测器基类。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import pandas as pd

from . import config
from .capacity_tracker import shanghai_to_ts_ms, ts_ms_to_shanghai


def derive_issue_and_obs_time(
    parsed_records: List[Dict[str, Any]],
    ts_alignment: str = "left",
) -> Tuple[pd.Timestamp, pd.Timestamp]:
    """根据输入历史测点 ``feats`` 的最新时间戳与对齐模式，确定起报时刻 ``issue_time`` 与 ``obs_time``。

    - ``left``（默认，适用左对齐 15min 测点或 1min/5min 原始测点）：
      ``obs_time = floor(max_ts, 15min)``，``issue_time = obs_time + 15min``；
    - ``right``（适用右对齐 15min 测点，如 ``10:00`` 代表 ``(09:45, 10:00]``）：
      ``issue_time = floor(max_ts, 15min)``，``obs_time = issue_time - 15min``。
    """
    if not parsed_records:
        raise ValueError("feats 不能为空，无法确定起报时刻")
    max_ts_ms = max(int(r["ts"]) for r in parsed_records)
    max_ts = ts_ms_to_shanghai(max_ts_ms)
    mode = (ts_alignment or "left").strip().lower()

    if mode == "right":
        issue_time = max_ts.floor("15min")
        obs_time = issue_time - pd.Timedelta(minutes=config.STEP_MINUTES)
    else:
        obs_time = max_ts.floor("15min")
        issue_time = obs_time + pd.Timedelta(minutes=config.STEP_MINUTES)
    return issue_time, obs_time


@dataclass
class ForecastPoint:
    """单个 15 分钟预测输出点（与业务方解析契约严格一致）。"""

    val: float
    ts: int  # 13 位毫秒时间戳


@dataclass
class ForecastResult:
    """单次单机推理结果（对外仅输出 ``to_data_list()``，其余字段供排障日志使用）。"""

    mode: str  # "24h" | "4h"
    station_id: str
    device_id: str
    issue_time: pd.Timestamp
    obs_time: pd.Timestamp
    c_eff_kw: float
    p_clip_kw: float
    points: List[ForecastPoint] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_data_list(self) -> List[Dict[str, Any]]:
        """转为业务方约定的 ``[{"val": xxx, "ts": xxxx}, ...]`` 列表。"""
        return [{"val": round(float(p.val), 3), "ts": int(p.ts)} for p in self.points]


def build_points_from_arrays(
    timestamps: pd.DatetimeIndex,
    pred_kw: Any,
) -> List[ForecastPoint]:
    """将时间轴与预测功率数组打包为毫秒时间戳 ``ForecastPoint`` 列表。"""
    return [
        ForecastPoint(val=float(v), ts=shanghai_to_ts_ms(ts))
        for ts, v in zip(timestamps, pred_kw)
    ]
