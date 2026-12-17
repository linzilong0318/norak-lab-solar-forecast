# -*- coding: utf-8 -*-
"""统一日志配置：输出到 stdout，容器内由 Docker/K8s 收集。"""
from __future__ import annotations

import logging
import sys

from . import config


def setup_logging() -> None:
    level = getattr(logging, config.LOG_LEVEL.upper(), logging.INFO)
    root = logging.getLogger()
    if root.handlers:  # 避免 uvicorn 等重复添加 handler
        root.setLevel(level)
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    root.addHandler(handler)
    root.setLevel(level)
    # nacos sdk 的周期性心跳/轮询日志较啰嗦，降到 WARNING
    logging.getLogger("nacos").setLevel(max(level, logging.WARNING))
