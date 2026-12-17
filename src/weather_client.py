# -*- coding: utf-8 -*-
"""内网三方天气预报接口接入、TTL 文件缓存、陈旧降级与历史气象归档模块。

对接协议（无需 API Key，左闭右闭，支持 ``tcc`` 单位 ``[0, 1)``）::

    POST http://10.20.200.210:8016/weather
    {
        "latitude": 31.024458,
        "longitude": 121.154053,
        "elevation": 5,
        "hourly": ["ssrd", "tcc", "t2m", "ws10m"],
        "daily": [],
        "strat_time": "2026-03-10 00:00:00",
        "end_time": "2026-03-12 00:00:00"
    }

缓存策略：
1. 全厂 7 台逆变器共享同一经纬度坐标的预报，命中 ``cache/weather_cache.json`` TTL 内免重复请求；
2. 内网气象接口瞬时异常时，允许使用未超 ``weather.stale_max_seconds`` 且覆盖当前预测窗的缓存降级；
3. 自动沉淀小时级历史气象至 ``cache/weather_history/<YYYY-MM-DD>.json``，供次日 Channel A 结算使用。
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd
import requests

from . import config

logger = logging.getLogger(__name__)

REQUIRED_HOURLY_FIELDS = ("ssrd", "tcc", "t2m", "ws10m")


class WeatherError(RuntimeError):
    """三方气象预报获取、解析或覆盖校验失败。"""


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)


def _hourly_dict_to_df(hourly: Dict[str, Any]) -> pd.DataFrame:
    if not isinstance(hourly, dict) or "time" not in hourly:
        raise WeatherError("天气响应缺少 hourly.time 字段")
    times = pd.to_datetime(hourly["time"])
    data: Dict[str, Any] = {}
    for col in REQUIRED_HOURLY_FIELDS:
        if col not in hourly:
            raise WeatherError(f"天气响应缺少必填气象字段 hourly.{col}")
        vals = hourly[col]
        if len(vals) != len(times):
            raise WeatherError(
                f"天气字段 hourly.{col} 长度 ({len(vals)}) 与 time 长度 ({len(times)}) 不一致"
            )
        data[col] = pd.to_numeric(pd.Series(vals), errors="coerce").to_numpy(dtype="float64")
    df = pd.DataFrame(data, index=times)
    df.index.name = "timestamp"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def _df_to_hourly_dict(df: pd.DataFrame) -> Dict[str, Any]:
    df_s = df.sort_index()
    out: Dict[str, Any] = {"time": [ts.strftime("%Y-%m-%d %H:%M:%S") for ts in df_s.index]}
    for col in REQUIRED_HOURLY_FIELDS:
        if col in df_s.columns:
            out[col] = [None if pd.isna(v) else float(v) for v in df_s[col].tolist()]
    return out


class WeatherClient:
    """内网三方天气接口客户端（含共享本地文件缓存与历史气象归档）。"""

    def __init__(self, cache_dir: Optional[Path] = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else config.CACHE_DIR
        self._lock = threading.Lock()

    @property
    def cache_file(self) -> Path:
        return self.cache_dir / "weather_cache.json"

    @property
    def history_dir(self) -> Path:
        return self.cache_dir / "weather_history"

    def get_hourly_forecast(
        self,
        issue_time: pd.Timestamp,
        remote_config: Dict[str, str],
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """获取覆盖 ``[issue_time - 5h, issue_time + 29h]`` 的小时级气象预报。

        Returns
        -------
        tuple[pd.DataFrame, dict]
            ``(小时级 DataFrame, 诊断元数据 dict 含 provider / cache_hit / stale_used)``。
        """
        # 向前后各多留 1 小时余量，确保 -37.5m / -30m 相位偏移和 ±3h F2 滑窗完全无边缘缺失
        req_start = (issue_time - pd.Timedelta(hours=config.WEATHER_LOOKBACK_HOURS + 1)).floor("h")
        req_end = (issue_time + pd.Timedelta(hours=config.WEATHER_LOOKAHEAD_HOURS + 1)).ceil("h")

        provider = (remote_config.get("weather.provider", "internal_http") or "internal_http").strip().lower()
        if provider == "local_csv":
            csv_path = (remote_config.get("weather.local_csv_path") or "").strip()
            if not csv_path:
                raise WeatherError("weather.provider=local_csv 时必须配置 weather.local_csv_path")
            df = self._load_local_csv(Path(csv_path), req_start, req_end)
            self._archive_daily_history(df, remote_config)
            return df, {"provider": "local_csv", "cache_hit": False, "stale_used": False}

        ttl_sec = float(remote_config.get("weather.cache_ttl_seconds", "1800"))
        stale_max_sec = float(remote_config.get("weather.stale_max_seconds", "21600"))
        now = time.time()

        # 1. 先检查共享文件缓存（有效 TTL 内且时间覆盖当前预测窗口）
        cached_df, cached_age = self._read_cache()
        if cached_df is not None and cached_age is not None and cached_age <= ttl_sec:
            if self._covers_window(cached_df, req_start, req_end):
                sub = cached_df.loc[(cached_df.index >= req_start) & (cached_df.index <= req_end)].copy()
                return sub, {
                    "provider": provider,
                    "cache_hit": True,
                    "cache_age_sec": round(cached_age, 1),
                    "stale_used": False,
                }

        # 2. 调用内网三方天气接口
        try:
            fresh_df = self._fetch_internal_http(req_start, req_end, remote_config)
            self._write_cache(fresh_df, fetched_at=now)
            self._archive_daily_history(fresh_df, remote_config)
            return fresh_df, {
                "provider": provider,
                "cache_hit": False,
                "cache_age_sec": 0.0,
                "stale_used": False,
            }
        except WeatherError as exc:
            # 3. 瞬时异常时尝试陈旧缓存降级
            if (
                cached_df is not None
                and cached_age is not None
                and cached_age <= stale_max_sec
                and self._covers_window(cached_df, req_start, req_end)
            ):
                logger.warning(
                    "三方天气接口异常，启用陈旧缓存降级 (age=%.0fs)：%s",
                    cached_age,
                    exc,
                )
                sub = cached_df.loc[(cached_df.index >= req_start) & (cached_df.index <= req_end)].copy()
                return sub, {
                    "provider": provider,
                    "cache_hit": True,
                    "cache_age_sec": round(cached_age, 1),
                    "stale_used": True,
                }
            raise

    def load_archived_day_hourly(self, target_date: str) -> Optional[pd.DataFrame]:
        """读取指定自然日（含前后各 1 天缓冲）的归档小时级气象，供 Channel A 昨日结算使用。"""
        d = pd.Timestamp(target_date).normalize()
        frames = []
        for delta in (-1, 0, 1):
            day_str = str((d + pd.Timedelta(days=delta)).date())
            p = self.history_dir / f"{day_str}.json"
            if p.exists():
                try:
                    raw = json.loads(p.read_text(encoding="utf-8"))
                    frames.append(_hourly_dict_to_df(raw))
                except Exception:
                    logger.warning("读取历史气象归档失败：%s", p, exc_info=True)
        if not frames:
            return None
        merged = pd.concat(frames, axis=0)
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        return merged

    def archive_hourly_dataframe(self, df: pd.DataFrame, retention_days: int = 14) -> None:
        """显式将小时级气象按自然日写入归档（供外部测试/离线初始化调用）。"""
        self._archive_daily_history(df, {"cache.telemetry_retention_days": str(retention_days)})

    # ------------------------------------------------------------------
    # 内部实现
    # ------------------------------------------------------------------
    def _fetch_internal_http(
        self,
        req_start: pd.Timestamp,
        req_end: pd.Timestamp,
        remote_config: Dict[str, str],
    ) -> pd.DataFrame:
        url = (remote_config.get("weather.url") or "").strip()
        if not url:
            raise WeatherError("Nacos 配置缺少 weather.url（内网天气接口地址）")
        start_key = (remote_config.get("weather.start_time_key") or "strat_time").strip()
        timeout = float(remote_config.get("weather.timeout_seconds", "10"))

        # 多向未来多查 12 小时，便于后续 15 分钟滚动连续命中缓存，减少接口调用次数
        fetch_end = req_end + pd.Timedelta(hours=12)
        payload = {
            "latitude": config.SITE_LATITUDE,
            "longitude": config.SITE_LONGITUDE,
            "elevation": int(round(config.SITE_ALTITUDE_M)),
            "hourly": list(REQUIRED_HOURLY_FIELDS),
            "daily": [],
            start_key: req_start.strftime("%Y-%m-%d %H:%M:%S"),
            "end_time": fetch_end.strftime("%Y-%m-%d %H:%M:%S"),
        }
        logger.info(
            "请求内网天气接口：%s [%s ~ %s]",
            url,
            payload[start_key],
            payload["end_time"],
        )
        try:
            resp = requests.post(
                url,
                json=payload,
                headers={"accept": "application/json", "Content-Type": "application/json"},
                timeout=timeout,
            )
            resp.raise_for_status()
            body = resp.json()
        except requests.RequestException as exc:
            raise WeatherError(f"调用内网天气接口失败：{exc}") from exc
        except ValueError as exc:
            raise WeatherError(f"内网天气接口返回非 JSON：{exc}") from exc

        df = _hourly_dict_to_df(body.get("hourly"))
        if not self._covers_window(df, req_start, req_end):
            raise WeatherError(
                f"内网天气接口返回区间 [{df.index.min()} ~ {df.index.max()}] "
                f"未能覆盖所需窗口 [{req_start} ~ {req_end}]"
            )
        return df

    @staticmethod
    def _load_local_csv(csv_path: Path, req_start: pd.Timestamp, req_end: pd.Timestamp) -> pd.DataFrame:
        if not csv_path.exists():
            raise WeatherError(f"本地气象 CSV 文件不存在：{csv_path}")
        df = pd.read_csv(csv_path, encoding="utf-8-sig", low_memory=False)
        t_col = "timestamp" if "timestamp" in df.columns else ("time" if "time" in df.columns else None)
        if t_col is None:
            raise WeatherError(f"本地气象 CSV 缺少 timestamp/time 列：{csv_path}")
        df[t_col] = pd.to_datetime(df[t_col])
        df = df.set_index(t_col).sort_index()
        df.index.name = "timestamp"
        missing = [c for c in REQUIRED_HOURLY_FIELDS if c not in df.columns]
        if missing:
            raise WeatherError(f"本地气象 CSV 缺少必填列 {missing}")
        sub = df.loc[(df.index >= req_start) & (df.index <= req_end), list(REQUIRED_HOURLY_FIELDS)].copy()
        if len(sub) < 4:
            raise WeatherError(f"本地气象 CSV 在 [{req_start} ~ {req_end}] 内仅 {len(sub)} 条记录")
        return sub

    @staticmethod
    def _covers_window(df: pd.DataFrame, req_start: pd.Timestamp, req_end: pd.Timestamp) -> bool:
        if len(df) == 0:
            return False
        # 允许首尾最多 1 小时以内的宽松容差（对齐仍满足核心 24h+上下文要求）
        return (
            df.index.min() <= req_start + pd.Timedelta(hours=1)
            and df.index.max() >= req_end - pd.Timedelta(hours=1)
        )

    def _read_cache(self) -> Tuple[Optional[pd.DataFrame], Optional[float]]:
        with self._lock:
            if not self.cache_file.exists():
                return None, None
            try:
                raw = json.loads(self.cache_file.read_text(encoding="utf-8"))
                fetched_at = float(raw["fetched_at"])
                df = _hourly_dict_to_df(raw["hourly"])
                return df, max(0.0, time.time() - fetched_at)
            except Exception:
                logger.warning("读取气象缓存失败，将重新拉取：%s", self.cache_file, exc_info=True)
                return None, None

    def _write_cache(self, df: pd.DataFrame, fetched_at: float) -> None:
        with self._lock:
            try:
                _atomic_write_json(
                    self.cache_file,
                    {"fetched_at": fetched_at, "hourly": _df_to_hourly_dict(df)},
                )
            except Exception:
                logger.warning("写入气象缓存失败：%s", self.cache_file, exc_info=True)

    def _archive_daily_history(self, df: pd.DataFrame, remote_config: Dict[str, str]) -> None:
        retention_days = int(remote_config.get("cache.telemetry_retention_days", "14"))
        with self._lock:
            self.history_dir.mkdir(parents=True, exist_ok=True)
            for day_ts, grp in df.groupby(df.index.normalize()):
                day_str = str(pd.Timestamp(day_ts).date())
                p = self.history_dir / f"{day_str}.json"
                merged_day = grp[list(REQUIRED_HOURLY_FIELDS)].copy()
                if p.exists():
                    try:
                        prev = _hourly_dict_to_df(json.loads(p.read_text(encoding="utf-8")))
                        merged_day = pd.concat([prev, merged_day], axis=0)
                        merged_day = merged_day[~merged_day.index.duplicated(keep="last")].sort_index()
                    except Exception:
                        pass
                try:
                    _atomic_write_json(p, _df_to_hourly_dict(merged_day))
                except Exception:
                    logger.warning("归档历史气象失败：%s", p, exc_info=True)

            # 按最新日期清理超期归档文件
            if len(df) > 0 and retention_days > 0:
                cutoff_date = (df.index.max().normalize() - pd.Timedelta(days=retention_days)).date()
                for fp in self.history_dir.glob("*.json"):
                    try:
                        file_date = pd.Timestamp(fp.stem).date()
                        if file_date < cutoff_date:
                            fp.unlink(missing_ok=True)
                    except Exception:
                        pass
