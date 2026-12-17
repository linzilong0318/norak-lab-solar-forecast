# -*- coding: utf-8 -*-
"""项目全局配置：三层配置单一入口（环境变量部署层 / Nacos 业务层 / 写死算法常数层）。

三层划分原则（遵循公司算法服务化模板）：
1. **部署配置（环境变量）**：端口、Nacos 连接与密文解密材料、模型/缓存目录、日志级别；
2. **业务配置（Nacos 配置中心，扁平 key=value，可热更新）**：内网天气接口地址与缓存 TTL、
   测点时间对齐与字段别名映射、设备外部 ID 映射与应急容量覆盖；
3. **算法常数（写死在本文件与 models/*.json）**：场站精确坐标、气象相位偏移、Clean23
   特征与后处理物理阈值、Channel A 物理判据、U2 锁定参数——严禁暴露给运维误改。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Tuple

# ---------------------------------------------------------------------------
# 路径（部署层）
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = Path(os.environ.get("MODEL_DIR", str(PROJECT_ROOT / "models")))
CACHE_DIR = Path(os.environ.get("CACHE_DIR", str(PROJECT_ROOT / "cache")))

MODEL_24H_TXT = MODEL_DIR / "model_24h.txt"
MODEL_24H_META = MODEL_DIR / "model_24h_meta.json"
MODEL_4H_U2_META = MODEL_DIR / "model_4h_u2.json"
CAPACITY_STATE_INIT = MODEL_DIR / "capacity_state_init.json"

# ---------------------------------------------------------------------------
# 服务（FastAPI）—— 部署相关，通过环境变量覆盖
# ---------------------------------------------------------------------------
SERVICE_NAME = "norak_solar_forecast"
SERVICE_HOST = os.environ.get("SERVICE_HOST", "0.0.0.0")
SERVICE_PORT = int(os.environ.get("SERVICE_PORT", "8008"))
SERVICE_IP = os.environ.get("SERVICE_IP")  # 注册到 Nacos 的 IP；为空则自动探测
ALGORITHM_PREFIX = os.environ.get("ALGORITHM_PREFIX", "/algorithm").rstrip("/")
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")
ALLOW_LOCAL_WITHOUT_NACOS = os.environ.get("ALLOW_LOCAL_WITHOUT_NACOS", "false").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

# ---------------------------------------------------------------------------
# Nacos —— 连接信息与 AES-256-GCM 解密材料（环境变量注入）
# ---------------------------------------------------------------------------
NACOS_IPADDR = os.environ.get("NACOS_IPADDR", "127.0.0.1:8848")
NACOS_NAMESPACE = os.environ.get("NACOS_NAMESPACE", "")
NACOS_USERNAME = os.environ.get("NACOS_USERNAME") or None
NACOS_PASSWORD = os.environ.get("NACOS_PASSWORD") or None
NACOS_GROUP = os.environ.get("NACOS_GROUP", "DEFAULT_GROUP")
NACOS_CLUSTER = os.environ.get("NACOS_CLUSTER", "DEFAULT")
NACOS_CONFIG_DATA_ID = os.environ.get("NACOS_CONFIG_DATA_ID", "norak-solar-forecast")
NACOS_HEARTBEAT_INTERVAL = 5

# 企业安全加密密钥派生三元组（无分隔符拼接后取 SHA-256 原始 32 字节）
DEPLOYMENT_NAME = os.environ.get("DEPLOYMENT_NAME", "")
DEPLOYMENT_PROJECT_UID = os.environ.get("DEPLOYMENT_PROJECT_UID", "")
AUTH_KEY = os.environ.get("AUTH_KEY", "")

# ---------------------------------------------------------------------------
# Nacos 业务配置兜底默认值（扁平 key=value，与配置中心同结构）
# ---------------------------------------------------------------------------
DEFAULT_REMOTE_CONFIG: Dict[str, str] = {
    # 内网三方天气预报接口（无需 API Key，左闭右闭，支持 tcc [0, 1)）
    "weather.provider": "internal_http",
    "weather.url": "http://10.20.200.210:8016/weather",
    "weather.start_time_key": "strat_time",
    "weather.timeout_seconds": "10",
    "weather.cache_ttl_seconds": "1800",
    "weather.stale_max_seconds": "21600",
    "weather.local_csv_path": "",
    # 业务侧输入测点时间戳对齐方式：left（[t, t+15m) 或高频原始点）| right（(t-15m, t]）
    "forecast.ts_alignment": "left",
    # 功率测点单位：kW | W（默认 kW，与标准化测点对齐）
    "telemetry.power_unit": "kW",
    # 本地文件缓存保留周期
    "cache.telemetry_retention_days": "14",
    "cache.rooftop_ref_retention_hours": "4",
}

# ---------------------------------------------------------------------------
# 算法常数（与 main 分支训练流程严格锁定，严禁随意修改）
# ---------------------------------------------------------------------------
SITE_NAME = "诺雅克实验中心光伏场站"
SITE_LATITUDE = 31.024458
SITE_LONGITUDE = 121.154053
SITE_ALTITUDE_M = 5.0
SITE_TIMEZONE = "Asia/Shanghai"

# 15 分钟左对齐时间网格与物理中点
STEP_MINUTES = 15
ASTRO_MIDPOINT_OFFSET_MIN = 7.5
HORIZON_STEPS_24H = 96
HORIZON_STEPS_4H = 16
WEATHER_LOOKBACK_HOURS = 4
WEATHER_LOOKAHEAD_HOURS = 28

# 气象 1h -> 15min 物理相位对齐偏移（经基准机与传感器偏移扫描锁定）
FLUX_SHIFT_MIN = -37.5
STATE_SHIFT_MIN = -30.0
KT_MAX_GAP_MINUTES = 90.0
MICROCLIMATE_DAYTIME_TEMP_BIAS_C = 2.06

# 四步物理后处理边界
DAYTIME_ELEVATION_DEG = 0.0
POSTPROCESS_UPPER_RATIO = 1.15

# Channel A 硬件装机与限电物理常数
FAULT_CODES = frozenset({"故障", "1", "5", "1536"})
STANDBY_CODES = frozenset({"待机", "自检"})
ROOFTOP_10X_BUG_THRESHOLD_A = 25.0
V_25C_CURTAIL_THRESHOLD_V = 660.0
V_TEMP_COEFF_V_PER_C = 2.2
SOUTH1_HARDWARE_SLOPE_KW = 20.8
DEFAULT_KW_PER_STRING = 7.5
DEFAULT_PARKING_PRIOR_KW = 21.0

# 4h U2 超短期实时观测瞬时因果判据
OBS_MIN_POWER_KW = 0.05
OBS_MIN_ELEVATION_DEG = 5.0
OBS_MIN_CS_GHI = 50.0
OBS_MAX_POWER_NORM = 1.8

# 4h 楼顶高信噪比天空参考站清单
ROOFTOP_REFERENCE_STATIONS: Tuple[str, ...] = (
    "楼顶-1号光伏",
    "楼顶-2号光伏",
    "楼顶-3号光伏",
)

# 7 台活跃建模逆变器固定静态元数据表（停车场北-4号已停更归档排除）
ACTIVE_STATIONS: Dict[str, Dict[str, Any]] = {
    "停车场南-1号光伏": {
        "station_id": "停车场南-1号光伏",
        "device_id": "680dda2034148a7a9a1f80ff",
        "area_group": "停车场南",
        "inverter_model": "parking_30kw",
        "rated_kw": 30.0,
        "is_rooftop": False,
    },
    "停车场南-2号光伏": {
        "station_id": "停车场南-2号光伏",
        "device_id": "680dda6f34148a7a9a1f8107",
        "area_group": "停车场南",
        "inverter_model": "parking_30kw",
        "rated_kw": 30.0,
        "is_rooftop": False,
    },
    "停车场南-3号光伏": {
        "station_id": "停车场南-3号光伏",
        "device_id": "680dda126be7cd0602d43ee6",
        "area_group": "停车场南",
        "inverter_model": "parking_30kw",
        "rated_kw": 30.0,
        "is_rooftop": False,
    },
    "停车场北-5号光伏": {
        "station_id": "停车场北-5号光伏",
        "device_id": "680dda61f068df4a1c955320",
        "area_group": "停车场北",
        "inverter_model": "parking_30kw",
        "rated_kw": 30.0,
        "is_rooftop": False,
    },
    "楼顶-1号光伏": {
        "station_id": "楼顶-1号光伏",
        "device_id": "673951f7816a2339b5d45333",
        "area_group": "楼顶",
        "inverter_model": "rooftop_new_120kw",
        "rated_kw": 120.0,
        "is_rooftop": True,
    },
    "楼顶-2号光伏": {
        "station_id": "楼顶-2号光伏",
        "device_id": "689410ea816a2339b551cdcb",
        "area_group": "楼顶",
        "inverter_model": "rooftop_150kw",
        "rated_kw": 150.0,
        "is_rooftop": True,
    },
    "楼顶-3号光伏": {
        "station_id": "楼顶-3号光伏",
        "device_id": "68be8d3d816a2339b507bfc4",
        "area_group": "楼顶",
        "inverter_model": "rooftop_150kw",
        "rated_kw": 150.0,
        "is_rooftop": True,
    },
}

DEVICE_ID_TO_STATION: Dict[str, str] = {
    meta["device_id"]: st_name for st_name, meta in ACTIVE_STATIONS.items()
}


def resolve_station_meta(
    raw_identifier: Any,
    remote_config: Dict[str, str] | None = None,
) -> Dict[str, Any]:
    """将业务传入的 ``properties.deviceID``（支持数字、24 位 device_id 或中文站点名）解析为标准站点元数据。

    解析优先级：
    1. Nacos 外部 ID 映射 ``device.id_map.<raw_id>=<station_id 或 device_id>``；
    2. 直接匹配内置 7 台 ``station_id``（中文名）；
    3. 直接匹配内置 7 台 ``device_id``（24 位 ID）。
    """
    if raw_identifier is None:
        raise ValueError("缺少逆变器标识 properties.deviceID")
    key = str(raw_identifier).strip()
    if not key:
        raise ValueError("逆变器标识 properties.deviceID 不能为空")

    rcfg = remote_config or {}
    mapped = rcfg.get(f"device.id_map.{key}")
    candidate = mapped.strip() if mapped else key

    if candidate in ACTIVE_STATIONS:
        return dict(ACTIVE_STATIONS[candidate])
    if candidate in DEVICE_ID_TO_STATION:
        return dict(ACTIVE_STATIONS[DEVICE_ID_TO_STATION[candidate]])

    raise ValueError(
        f"未识别的逆变器标识 deviceID={key!r}（支持内置 7 台 device_id/中文名，"
        f"或在 Nacos 配置 device.id_map.{key}=<站点名>）"
    )
