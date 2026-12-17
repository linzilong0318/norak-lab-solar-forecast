# -*- coding: utf-8 -*-
"""24 小时短期光伏功率预测器（原生 LightGBM Booster，未来 96 步）。

严格复用训练侧 ``Clean23`` 23 维特征、固定类别字典顺序与四步物理后处理；
直接加载由 ``export_model.py`` 导出的 LightGBM 原生文本模型 ``models/model_24h.txt``，
无需 ``scikit-learn`` 与 ``joblib``。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config
from .features import add_24h_static_and_context_features
from .inference_base import ForecastResult, build_points_from_arrays
from .postprocess import postprocess_power
from .weather_align import build_aligned_weather_and_astro


class Solar24hPredictor:
    """24h 短期基座预测器（M3 + T3 + LGB_rich 原生 LightGBM Booster）。"""

    def __init__(
        self,
        model_path: Path = config.MODEL_24H_TXT,
        meta_path: Path = config.MODEL_24H_META,
    ) -> None:
        self.model_path = Path(model_path)
        self.meta_path = Path(meta_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"未找到 24h LightGBM 原生模型文件：{self.model_path}")
        if not self.meta_path.exists():
            raise FileNotFoundError(f"未找到 24h 模型元数据文件：{self.meta_path}")

        self.meta: Dict[str, Any] = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.booster = lgb.Booster(model_file=str(self.model_path))
        self.feature_cols: list[str] = list(self.meta["feature_cols"])
        self.cat_categories: Dict[str, list[str]] = dict(self.meta["cat_categories"])
        self.daytime_elevation_deg: float = float(self.meta["postprocess"]["daytime_elevation_deg"])
        self.upper_ratio: float = float(self.meta["postprocess"]["upper_ratio"])
        self.train_end: str = str(self.meta.get("train_end", ""))
        self.num_trees: int = int(self.booster.num_trees())

    def _apply_categories(self, df: pd.DataFrame) -> pd.DataFrame:
        x = df[self.feature_cols].copy()
        for col, cats in self.cat_categories.items():
            if col in x.columns:
                x[col] = x[col].astype(str).astype(pd.CategoricalDtype(categories=cats))
        return x

    def predict_y_norm_frame(
        self,
        station_meta: Dict[str, Any],
        hourly_weather: pd.DataFrame,
        target_timestamps: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        """为指定单台逆变器与目标 15min 时间轴构造 Clean23 特征并输出标准化基座预测 ``y_norm_24h``。

        为确保 F2 前后 ±3 小时滑窗与爬坡特征零边缘畸变，自动围绕 ``target_timestamps`` 前后扩展
        ``±WEATHER_LOOKBACK_HOURS``（4 小时）计算上下文后再精确切片返回。
        """
        t_min = target_timestamps.min()
        t_max = target_timestamps.max()
        ctx_start = t_min - pd.Timedelta(hours=config.WEATHER_LOOKBACK_HOURS)
        ctx_end = t_max + pd.Timedelta(hours=config.WEATHER_LOOKBACK_HOURS)

        aligned = build_aligned_weather_and_astro(hourly_weather, ctx_start, ctx_end)
        panel = aligned.reset_index()
        panel["station_id"] = station_meta["station_id"]
        panel["area_group"] = station_meta["area_group"]
        panel["inverter_model"] = station_meta["inverter_model"]
        panel["rated_kw"] = np.float32(station_meta["rated_kw"])

        panel = add_24h_static_and_context_features(
            panel,
            microclimate_bias_c=config.MICROCLIMATE_DAYTIME_TEMP_BIAS_C,
            require_context_buffer=False,
        )

        # 精确切片至目标时间戳（顺序与 target_timestamps 一致）
        sub = panel.set_index("timestamp").reindex(target_timestamps).reset_index()
        day_mask = (~sub["is_night"].to_numpy(dtype=bool)) & sub[self.feature_cols].notna().all(axis=1).to_numpy()

        y_norm = np.zeros(len(sub), dtype="float64")
        if day_mask.any():
            x_day = self._apply_categories(sub.loc[day_mask])
            y_norm[day_mask] = np.asarray(self.booster.predict(x_day), dtype="float64")

        sub["y_norm_24h"] = y_norm
        return sub

    def predict_24h(
        self,
        station_meta: Dict[str, Any],
        issue_time: pd.Timestamp,
        obs_time: pd.Timestamp,
        hourly_weather: pd.DataFrame,
        c_eff_kw: float,
        p_clip_kw: float,
        include_obs_for_cache: bool = False,
    ) -> Tuple[ForecastResult, pd.DataFrame]:
        """执行 24 小时（96 步）短期功率预测。

        当 ``include_obs_for_cache=True`` 时同步推理 ``obs_time``，便于楼顶机顺带更新天空公告板。
        """
        target_grid = pd.date_range(
            issue_time,
            periods=config.HORIZON_STEPS_24H,
            freq=f"{config.STEP_MINUTES}min",
            name="timestamp",
        )
        eval_grid = pd.DatetimeIndex([obs_time]).append(target_grid) if include_obs_for_cache else target_grid

        pred_df = self.predict_y_norm_frame(station_meta, hourly_weather, eval_grid)
        target_df = pred_df.iloc[1:].reset_index(drop=True) if include_obs_for_cache else pred_df

        pred_kw = postprocess_power(
            y_norm_pred=target_df["y_norm_24h"].to_numpy(dtype="float64"),
            c_eff_kw=c_eff_kw,
            p_clip_kw=p_clip_kw,
            rated_kw=float(station_meta["rated_kw"]),
            solar_elevation=target_df["solar_elevation"].to_numpy(dtype="float64"),
            daytime_elevation_deg=self.daytime_elevation_deg,
            upper_ratio=self.upper_ratio,
        )

        is_night = target_df["solar_elevation"].to_numpy(dtype="float64") <= self.daytime_elevation_deg
        n_night = int(is_night.sum())
        night_zero_ok = int(np.sum(pred_kw[is_night] == 0.0)) if n_night > 0 else 0

        result = ForecastResult(
            mode="24h",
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
            },
        )
        return result, pred_df
