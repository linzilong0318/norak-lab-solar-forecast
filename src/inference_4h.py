# -*- coding: utf-8 -*-
"""4 小时超短期光伏功率预测器（锁定 U2 晴空缩放双参数指数衰减 + h=12..16 余弦收尾）。

严格对齐第 7 阶段验收方案（不使用 U3 树模型）：
1. 仅 2 个全局解析参数 ``(alpha, tau_steps)`` + 零额外参数晴空辐照比例缩放；
2. 尾段 ``h = 12..16`` 施加余弦平滑收尾窗，保证 ``h = 16`` 残差精确归零（``0.000 kW``），
   与 ``/infer/24h`` 的第 16~17 步实现绝对零跳变无缝拼接；
3. 自身优先（``w_self = 1.0``）+ 楼顶天空公告板救场四态兜底：
   - 态 1（自身有效）：使用自身实时残差 ``e_i(t_obs)``；
   - 态 2（自身无效/削顶 但 楼顶有效）：借用楼顶 3 机有效残差中位数 ``e_roof(t_obs)``；
   - 态 3（自身有效 但 楼顶全断联）：使用自身实时残差；
   - 态 4（两者皆无效）：强制 ``delta ≡ 0.0``，100% 无损退回 24h 基座。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from . import config
from .capacity_tracker import CapacityTracker
from .inference_24h import Solar24hPredictor
from .inference_base import ForecastResult, build_points_from_arrays
from .postprocess import postprocess_power


class Solar4hU2Predictor:
    """4h 超短期残差精修预测器（纯 U2 解析公式 + 24h 基座协同）。"""

    def __init__(
        self,
        predictor_24h: Solar24hPredictor,
        u2_meta_path: Path = config.MODEL_4H_U2_META,
    ) -> None:
        self.predictor_24h = predictor_24h
        self.u2_meta_path = Path(u2_meta_path)
        if not self.u2_meta_path.exists():
            raise FileNotFoundError(f"未找到 4h U2 参数文件：{self.u2_meta_path}")

        self.meta: Dict[str, Any] = json.loads(self.u2_meta_path.read_text(encoding="utf-8"))
        u2 = self.meta["u2_params"]
        self.alpha: float = float(u2["alpha"])
        self.tau_steps: float = float(u2["tau_steps"])
        self.w_self: float = float(u2.get("w_self", 1.0))
        self.allow_rooftop_fallback: bool = bool(u2.get("allow_rooftop_fallback", True))
        self.use_cs_scaling: bool = bool(u2.get("use_cs_scaling", True))
        self.horizon_steps: int = int(self.meta.get("horizon_steps", config.HORIZON_STEPS_4H))
        self.tail_taper_start_h: Optional[int] = self.meta.get("tail_taper_start_h", 12)
        self.daytime_elevation_deg: float = float(self.meta["postprocess"]["daytime_elevation_deg"])
        self.upper_ratio: float = float(self.meta["postprocess"]["upper_ratio"])
        self.train_end: str = str(self.meta.get("train_end", ""))

    def predict_4h(
        self,
        station_meta: Dict[str, Any],
        issue_time: pd.Timestamp,
        obs_time: pd.Timestamp,
        hourly_weather: pd.DataFrame,
        parsed_records: List[Dict[str, Any]],
        c_eff_kw: float,
        p_clip_kw: float,
        capacity_tracker: CapacityTracker,
        remote_config: Dict[str, str],
    ) -> ForecastResult:
        """执行 4 小时（16 步）超短期精修预测。"""
        target_grid = pd.date_range(
            issue_time,
            periods=self.horizon_steps,
            freq=f"{config.STEP_MINUTES}min",
            name="timestamp",
        )
        eval_grid = pd.DatetimeIndex([obs_time]).append(target_grid)

        # 1. 用 24h 基座模型统一预测 obs_time 与未来 16 步的 y_norm_24h
        pred_df = self.predictor_24h.predict_y_norm_frame(station_meta, hourly_weather, eval_grid)
        obs_row = pred_df.iloc[0]
        fut_df = pred_df.iloc[1:].reset_index(drop=True)

        obs_elev = float(obs_row["solar_elevation"])
        obs_cs_ghi = float(obs_row["cs_ghi"])
        obs_t2m_c = float(obs_row["t2m_c"]) if pd.notna(obs_row["t2m_c"]) else 25.0
        obs_y_base = float(obs_row["y_norm_24h"])

        # 2. 聚合 [obs_time, obs_time + 15min) 实时遥测并执行严格瞬时因果判据
        obs_tel = capacity_tracker.extract_obs_slot_telemetry(
            station_meta=station_meta,
            current_records=parsed_records,
            obs_time=obs_time,
            t2m_c_obs=obs_t2m_c,
            solar_elev_obs=obs_elev,
        )
        p_obs = obs_tel["active_power_kw"]
        p_norm_obs = (p_obs / max(c_eff_kw, 1e-6)) if p_obs is not None else None

        self_valid = (
            p_obs is not None
            and p_obs > config.OBS_MIN_POWER_KW
            and obs_elev >= config.OBS_MIN_ELEVATION_DEG
            and obs_cs_ghi >= config.OBS_MIN_CS_GHI
            and p_norm_obs is not None
            and p_norm_obs <= config.OBS_MAX_POWER_NORM
            and (not obs_tel["is_fault_status"])
            and (not obs_tel["is_curtailed_point"])
            and np.isfinite(obs_y_base)
        )
        self_resid = float(p_norm_obs - obs_y_base) if (self_valid and p_norm_obs is not None) else None

        # 3. 若当前设备属于楼顶 3 机，刷新共享天空公告板
        ret_hours = int(remote_config.get("cache.rooftop_ref_retention_hours", "4"))
        capacity_tracker.update_rooftop_sky_ref(
            obs_time=obs_time,
            station_id=station_meta["station_id"],
            self_resid=self_resid,
            obs_valid=self_valid,
            retention_hours=ret_hours,
        )

        # 4. 四态兜底构造参考残差 e_ref
        roof_med, roof_cnt = capacity_tracker.get_rooftop_sky_ref(obs_time)
        roof_valid = (roof_cnt >= 1) and (roof_med is not None) and np.isfinite(roof_med)

        if self_valid and roof_valid:
            e_ref = self.w_self * float(self_resid) + (1.0 - self.w_self) * float(roof_med)
            rt_source = "self" if self.w_self >= 1.0 else "self_and_rooftop"
            has_any_rt = True
        elif self_valid:
            e_ref = float(self_resid)
            rt_source = "self_only"
            has_any_rt = True
        elif self.allow_rooftop_fallback and roof_valid:
            e_ref = float(roof_med)
            rt_source = "rooftop_fallback"
            has_any_rt = True
        else:
            e_ref = 0.0
            rt_source = "none_fallback_24h"
            has_any_rt = False

        # 5. U2 晴空缩放双参数指数衰减 + h=12..16 余弦零跳变收尾
        h = np.arange(1, self.horizon_steps + 1, dtype="float64")
        target_cs = fut_df["cs_ghi"].to_numpy(dtype="float64")
        target_elev = fut_df["solar_elevation"].to_numpy(dtype="float64")
        is_night = target_elev <= self.daytime_elevation_deg

        if self.use_cs_scaling:
            cs_ratio = np.clip(target_cs / max(obs_cs_ghi, 50.0), 0.0, 2.0)
        else:
            cs_ratio = np.ones_like(h)

        raw_delta = self.alpha * np.exp(-h / max(self.tau_steps, 1e-6)) * cs_ratio * e_ref
        delta = np.where((~is_night) & has_any_rt, raw_delta, 0.0)

        if self.tail_taper_start_h is not None:
            span = float(self.horizon_steps + 1 - self.tail_taper_start_h)
            prog = np.clip((h - (self.tail_taper_start_h - 1)) / max(span, 1.0), 0.0, 1.0)
            taper = np.where(h >= self.tail_taper_start_h, 0.5 * (1.0 + np.cos(np.pi * prog)), 1.0)
            delta = delta * taper

        y_norm_4h = fut_df["y_norm_24h"].to_numpy(dtype="float64") + delta

        # 6. 四步物理后处理还原
        pred_kw = postprocess_power(
            y_norm_pred=y_norm_4h,
            c_eff_kw=c_eff_kw,
            p_clip_kw=p_clip_kw,
            rated_kw=float(station_meta["rated_kw"]),
            solar_elevation=target_elev,
            daytime_elevation_deg=self.daytime_elevation_deg,
            upper_ratio=self.upper_ratio,
        )

        n_night = int(is_night.sum())
        night_zero_ok = int(np.sum(pred_kw[is_night] == 0.0)) if n_night > 0 else 0

        return ForecastResult(
            mode="4h",
            station_id=station_meta["station_id"],
            device_id=station_meta["device_id"],
            issue_time=issue_time,
            obs_time=obs_time,
            c_eff_kw=c_eff_kw,
            p_clip_kw=p_clip_kw,
            points=build_points_from_arrays(target_grid, pred_kw),
            diagnostics={
                "steps": len(pred_kw),
                "min_kw": float(np.min(pred_kw)),
                "max_kw": float(np.max(pred_kw)),
                "mean_kw": float(np.mean(pred_kw)),
                "night_zeros": f"{night_zero_ok}/{n_night}",
                "obs_samples": obs_tel["n_samples"],
                "obs_power_kw": p_obs,
                "obs_pv_max_v_25c": obs_tel["pv_max_v_25c"],
                "obs_is_fault": obs_tel["is_fault_status"],
                "obs_is_curtailed": obs_tel["is_curtailed_point"],
                "self_valid": self_valid,
                "self_resid": round(self_resid, 5) if self_resid is not None else None,
                "rooftop_ref_cnt": roof_cnt,
                "rooftop_ref_med": round(roof_med, 5) if roof_med is not None else None,
                "rt_source": rt_source,
                "e_ref": round(e_ref, 5),
                "delta_h1": round(float(delta[0]), 5),
                "delta_h16": round(float(delta[-1]), 5),
            },
        )
