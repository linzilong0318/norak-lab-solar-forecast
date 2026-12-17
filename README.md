# 诺雅克光伏发电预测推理服务（`infer` 分支）

本分支为诺雅克实验中心光伏场站 **24 小时短期（96 步）+ 4 小时超短期（16 步）** 光伏功率滚动预测的专属独立推理服务（完整训练代码与实验数据保留在 `main` 分支）。服务严格遵循公司算法服务化部署模板（FastAPI + Nacos 注册/热更新 + AES-256-GCM 密文密码解密 + Python 3.11 双架构 Docker 打包）。

---

## 1. 总体架构

```text
业务方（单台逆变器调用）
   │  POST /algorithm/infer/24h 或 /algorithm/infer/4h
   │  {"properties": {"deviceID": "..."}, "feats": [{"ts": <ms>, ...}, ...]}
   ▼
┌─────────────────────────────────────────────────────────────┐
│ 服务层  src/service_solar_forecast.py + src/logging_setup.py│
│   - lifespan：Nacos 密码解密/初始化/注册 → 加载双模型与缓存  │
│   - 统一业务信封（HTTP 200，5 位码 00000，毫秒时间戳列表）  │
├─────────────────────────────────────────────────────────────┤
│ 接入层                                                       │
│   src/crypto_utils.py   AES-256-GCM (ENC:v1) 密码解密       │
│   src/nacos_client.py   服务注册/5s 心跳/反注册 + 配置热更新│
│   src/weather_client.py 内网天气 POST 接口 + 共享 TTL 缓存  │
├─────────────────────────────────────────────────────────────┤
│ 算法层（不感知 HTTP / Nacos）                                │
│   src/weather_align.py    pvlib 天文基准 + -37.5m/-30m 对齐 │
│   src/features.py         Clean23 23维特征 + Faiman 温升    │
│   src/capacity_tracker.py 单机遥测缓存 + Channel A 因果结算 │
│   src/inference_24h.py    原生 LightGBM Booster (96 步)     │
│   src/inference_4h.py     U2 晴空缩放衰减 + 余弦收尾 (16 步)│
│   src/postprocess.py      四步物理后处理（夜间精确归零）    │
├─────────────────────────────────────────────────────────────┤
│ 配置层  src/config.py                                        │
│   环境变量（部署）/ Nacos 配置中心（业务）/ 写死（算法常数）│
└─────────────────────────────────────────────────────────────┘
```

---

## 2. 目录结构

```text
.
├── Dockerfile.amd64                # ARM 打包机两阶段交叉编译（Python 3.11，Stage 2 零 RUN）
├── Dockerfile.arm64                # linux/arm64 单阶段原生构建（Python 3.11）
├── pyproject.toml / .python-version# Python 3.11 推理运行时依赖
├── inference_input.json            # 标准联调请求样例
├── cache/                          # 运行时本地文件缓存目录（生产挂载持久化卷）
├── models/
│   ├── model_24h.txt               # 原生 LightGBM 文本模型（159 棵树）
│   ├── model_24h_meta.json         # Clean23 特征顺序与固定类别字典
│   ├── model_4h_u2.json            # 锁定 U2 双参数与 h=12..16 余弦收尾配置
│   └── capacity_state_init.json    # 7 台活跃机 Channel A 热启动快照（截至 2026-11-30）
└── src/                            # 全部推理代码平铺在 src/ 下
    ├── config.py
    ├── logging_setup.py
    ├── crypto_utils.py
    ├── nacos_client.py
    ├── weather_client.py
    ├── weather_align.py
    ├── features.py
    ├── capacity_tracker.py
    ├── postprocess.py
    ├── inference_base.py
    ├── inference_24h.py
    ├── inference_4h.py
    ├── service_solar_forecast.py   # FastAPI 入口：python -m src.service_solar_forecast
    ├── cli_infer.py                # 本地 CLI 推理脚本
    └── export_model.py             # 一次性导出脚本（不进镜像）
```

---

## 3. 接口文档与错误码

路由前缀由 `ALGORITHM_PREFIX` 环境变量控制（默认 `/algorithm`）：

| 接口 | 方法 | 说明 |
| :--- | :---: | :--- |
| `{prefix}/health` | GET | 健康检查：双模型加载、Nacos 注册、天气源与容量缓存状态 |
| `{prefix}/infer/24h` | POST | 单设备 24 小时短期预测，返回 **96** 步 `{"val", "ts"}` |
| `{prefix}/infer/4h` | POST | 单设备 4 小时超短期预测，返回 **16** 步 `{"val", "ts"}` |

### 请求体约定（`POST /algorithm/infer/24h` & `/4h`）

```json
{
  "properties": {
    "deviceID": "673951f7816a2339b5d45333"
  },
  "feats": [
    {
      "ts": 1794707100000,
      "active_power": 18.42,
      "status": "并网",
      "pv1_i": 3.2,
      "pv2_i": 3.1
    }
  ]
}
```

- `properties.deviceID`：支持内置 7 台 24 位 `device_id`、中文站点名，或通过 Nacos 配置 `device.id_map.<id>=<站点名>` 映射业务侧数字 ID（如 `device.id_map.1=楼顶-1号光伏`）。
- `feats`：单设备历史测点时间列表，必含 13 位毫秒时间戳 `ts`；推荐同步传入功率 `active_power`、状态 `status`，以及停车场 `pv1_v / pv2_v / pv1_i / pv2_i` 或楼顶 `pv1_i ~ pv24_i` 遥测以驱动 Channel A 有效装机与削顶自适应。

### 响应体约定（HTTP 状态码恒为 200）

```json
{
  "success": true,
  "status": "UP",
  "code": "00000",
  "message": "",
  "data": [
    { "val": 52.341, "ts": 1794708000000 },
    { "val": 54.128, "ts": 1794708900000 }
  ]
}
```

| code | 含义 |
| :---: | :--- |
| `00000` | 成功 |
| `10001` | 模型未加载 |
| `10002` | Nacos 不可用 |
| `10003` | 内网三方天气接口获取失败 |
| `10004` | 请求体或设备 ID 参数校验失败 |
| `10500` | 推理过程异常 |

---

## 4. 本地文件缓存与 Channel A 因果更新说明

由于业务方不提供缓存，服务在 `CACHE_DIR`（默认 `./cache`，生产建议挂载持久化卷）下自动维护 4 类文件缓存：

1. **热启动容量档案 (`cache/capacity_state.json`)**：首次启动自动复制 `models/capacity_state_init.json`（截至 `2026-11-30` 的 7 台机完整状态机快照），上线首条请求即具备准确的 `c_eff_kw` 与 `南-1` 削顶上限 `p_clip_kw`。
2. **每日遥测记账本 (`cache/telemetry/<device_id>/<YYYY-MM-DD>.jsonl`)**：当日内每次推理只读昨日已结算的容量参数，同时将本次 `feats` 按 `ts` 去重追加进当日记账本；次日过零点后的首次请求自动用昨日完整遥测与历史气象完成 Channel A 因果结算（含楼顶 10× 电流 Bug 修复与 2 日确认拓扑重置、停车场 `V_25C > 660V` 限电判别与施密特滞回）并原子更新 `capacity_state.json`。
3. **楼顶天空公告板 (`cache/rooftop_sky_ref.json`)**：楼顶 3 机请求时顺手写入最新 `obs_time` 的有效实时残差，供处于限电平顶态的 `停车场南-1号` 在 `/infer/4h` 自动借力救场。
4. **共享天气缓存 (`cache/weather_cache.json` + `cache/weather_history/`)**：全厂共享内网天气接口结果（默认 TTL 1800s，接口抖动时最长容忍 6h 陈旧缓存降级）。

---

## 5. 配置清单

### 环境变量（部署层）

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `SERVICE_HOST` | `0.0.0.0` | 监听地址 |
| `SERVICE_PORT` | `8008` | 监听与 Nacos 注册端口 |
| `SERVICE_IP` | 自动探测 | 注册到 Nacos 的实例 IP |
| `ALGORITHM_PREFIX` | `/algorithm` | 路由前缀 |
| `LOG_LEVEL` | `INFO` | stdout 日志级别 |
| `MODEL_DIR` | `./models` | 模型文件目录 |
| `CACHE_DIR` | `./cache` | 本地持久化缓存目录 |
| `ALLOW_LOCAL_WITHOUT_NACOS` | `false` | 仅本地无 Nacos 联调时设为 `true` |
| `NACOS_IPADDR` | `127.0.0.1:8848` | Nacos 地址 |
| `NACOS_NAMESPACE` | 空（public） | Nacos 命名空间 |
| `NACOS_USERNAME` / `NACOS_PASSWORD` | 空 | 认证信息（密码支持 `ENC:v1:...` AES-256-GCM 密文） |
| `DEPLOYMENT_NAME` / `DEPLOYMENT_PROJECT_UID` / `AUTH_KEY` | 空 | AES-256-GCM 密钥派生三元组（无分隔符拼接取 SHA-256） |
| `NACOS_GROUP` | `DEFAULT_GROUP` | 配置分组 |
| `NACOS_CLUSTER` | `DEFAULT` | 注册实例集群名 |
| `NACOS_CONFIG_DATA_ID` | `norak-solar-forecast` | 业务配置 `data_id` |

服务名固定为 `norak_solar_forecast`，心跳 5 秒。

### Nacos 配置中心（`norak-solar-forecast`，扁平 `key=value`，支持热更新）

```properties
weather.provider=internal_http
weather.url=http://10.20.200.210:8016/weather
weather.start_time_key=strat_time
weather.timeout_seconds=10
weather.cache_ttl_seconds=1800
weather.stale_max_seconds=21600
forecast.ts_alignment=left
telemetry.power_unit=kW
# 可选：业务侧数字 deviceID 映射
# device.id_map.1=楼顶-1号光伏
# 可选：业务侧测点字段名映射
# telemetry.field_map.active_power=active_power
```

---

## 6. Docker 构建与本地运行

```bash
# 构建 amd64 镜像（ARM 打包机零 RUN 交叉编译，Python 3.11）
docker build -f Dockerfile.amd64 -t norak-solar-forecast:amd64 .

# 构建 arm64 镜像
docker build -f Dockerfile.arm64 -t norak-solar-forecast:arm64 .

# 启动容器（挂载持久化缓存目录 /app/cache）
docker run -d -p 8008:8008 \
  -v /data/solar-cache:/app/cache \
  -e NACOS_IPADDR=<nacos:8848> \
  -e NACOS_NAMESPACE=<ns> \
  -e NACOS_USERNAME=<user> \
  -e NACOS_PASSWORD="ENC:v1:..." \
  -e DEPLOYMENT_NAME=<name> \
  -e DEPLOYMENT_PROJECT_UID=<uid> \
  -e AUTH_KEY=<key> \
  norak-solar-forecast:amd64
```

### 本地开发与 CLI

```bash
# 模型自检
python -m src.cli_infer self-check

# 启动本地服务（无 Nacos 联调模式）
ALLOW_LOCAL_WITHOUT_NACOS=true python -m src.service_solar_forecast

# 运行全部单元测试
pytest -v
```
