# -*- coding: utf-8 -*-
"""四步物理后处理还原模块（与 main 分支 evaluation.py 100% 一致）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def postprocess_power(
    y_norm_pred: np.ndarray | pd.Series,
    c_eff_kw: np.ndarray | pd.Series | float,
    p_clip_kw: np.ndarray | pd.Series | float,
    rated_kw: np.ndarray | pd.Series | float,
    solar_elevation: np.ndarray | pd.Series,
    daytime_elevation_deg: float = config.DAYTIME_ELEVATION_DEG,
    upper_ratio: float = config.POSTPROCESS_UPPER_RATIO,
) -> np.ndarray:
    """四步物理后处理还原：将标准化预测值 ``y_norm_pred`` 还原为真实物理功率 ``pred_kw``。

    1. 非负截断：``max(y_norm, 0)``；
    2. 硬件装机还原并叠加限电削顶：``min(C_eff * y_norm, P_clip)``；
    3. 铭牌安全硬上限：截断于 ``[0, 1.15 * rated_kw]``；
    4. 夜间强制归零：当 ``solar_elevation <= daytime_elevation_deg`` 时严格输出 ``0.0``。
    """
    yn = np.maximum(np.asarray(y_norm_pred, dtype="float64"), 0.0)
    ce = np.asarray(c_eff_kw, dtype="float64")
    pc = np.asarray(p_clip_kw, dtype="float64")
    rk = np.asarray(rated_kw, dtype="float64")
    el = np.asarray(solar_elevation, dtype="float64")

    p_kw = np.minimum(ce * yn, pc)
    p_kw = np.clip(p_kw, 0.0, rk * upper_ratio)
    p_kw = np.where(el <= daytime_elevation_deg, 0.0, p_kw)
    return p_kw
