# norak-lab-solar-forecast

诺雅克实验中心光伏场站 **每 15 分钟滚动光伏功率预测**工程，包含 **24 小时短期预测（96 步）** 与 **4 小时超短期预测（16 步）** 双模型线上协同体系。项目采用 **轻量核心库 `src/norak_solar/` + 阶段交互式 Notebook + 单元测试防线** 架构，全部数据资产统一以 **UTF-8-SIG `.csv`** 存储，兼容本地 `uv` 环境与 Google Colab。

---

## 1. 场站与业务目标速览

- **场站精确坐标**：`31.024458°N, 121.154053°E`（上海松江诺雅克实验中心，海拔约 `5 m`，时区 `Asia/Shanghai`, UTC+08:00）。
- **活跃建模机组（7 台，总铭牌装机 540 kW）**：
  - **停车场区域**（`parking_30kw`，单台 `30 kW`）：`停车场南-1号`、`停车场南-2号`、`停车场南-3号`、`停车场北-5号`（注：`停车场北-4号` 自 `2026-01-22` 停更，已归档排除）。
  - **楼顶区域**：`楼顶-1号`（`rooftop_new_120kw`，`120 kW`）、`楼顶-2号` & `楼顶-3号`（`rooftop_150kw`，各 `150 kW`）。
- **双模型每 15 分钟滚动协同交付**：
  1. **24h 短期基座模型（未来 96 步）**：纯商业版 EC HRES 气象预报 + `pvlib` 精确天文几何 + Channel A 因果硬件装机与限电削顶，**不依赖实时功率滞后**，断联时可独立兜底。
  2. **4h 超短期精修模型（未来 16 步）**：在 24h 基座严格折外（OOF）预测之上学习步长条件残差，融合截至 `t_obs = t0 - 15min` 的自身实时状态与楼顶 1 分钟高信噪比天空参考，实现 `15m ~ 4h` 精度跃升且与 24h 第 17 步无缝拼接。
- **核心评测口径（全部基于映射回真实功率 kW 后计算）**：
  $$\text{Accuracy} = \left(1 - \frac{\text{RMSE}}{P_{\text{denom}}}\right) \times 100\%$$
  分母 $P_{\text{denom}}$ 在 [`config/config.yaml`](config/config.yaml) 中可配置（默认铭牌容量 `rated_kw`），强制同时汇报 **全天准确率（含夜间精确归零）** 与 **白天准确率（`solar_elevation > 0°`）**。
- **常用代号速查**（完整总字典见 [`docs/01_station_data_overview.md`](docs/01_station_data_overview.md) §2.2–2.3）：
  - **固定基线**：`B0_24h`（24h 昨日持续法）、`B1_24h`（24h 零参数水平物理基线）、`B0_4h`（4h 实测持续法）；
  - **24h 特征组**：`F0`（核心气象+天文）、`F1`（水平物理派生+辅助气象）、`F2`（气象预报前后文）、`F3`（静态属性+季节）、`Clean23`（锁定 23 维）；
  - **24h 共享架构**：`M3`（全厂 7 机全局共享 1 个模型）、`M1`（7 台单机各自独立 7 个模型）、`M2a / M2b`（按区域/机型分组 2 / 4 个模型）；
  - **24h 训练气象源**：`T1`（纯 Day-0 近实况）、`T2`（纯 Day-1 预报）、`T3`（Day-0/Day-1 1:1 混合增强，`T3b/T3c` 为降权对照）；
  - **4h 超短期方案**：`U0 ~ U3`（持续法 / 24h 直出 / 指数衰减残差 / LightGBM 步长条件残差）。

---

## 2. 端到端数据与建模流水线

```mermaid
flowchart LR
    A["多源原始数据<br/>8台逆变器 .csv.gz<br/>ECMWF IFS 9km 存档 .csv<br/>场站环境传感器 .csv"] --> B["阶段 02: 深度 EDA<br/>断档/相位滞后/电气变点/10x Bug 溯源"]
    B --> C["阶段 03: 清洗与标准化<br/>-37.5m kt 升频 + Channel A 硬件装机<br/>导出去耦合 interim 与 Day-1/Day-0 宽表"]
    C --> D["阶段 04: 评测与基线<br/>6折跨季节 CV + 36天封存 Holdout<br/>建立 B0_24h / B1_24h / B0_4h 三大基线"]
    D --> E["阶段 05: 特征工程与消融<br/>F0 → F1 → F2 → F3 → 逆向剪枝<br/>锁定 23 维 Clean23 (仅需 4 个气象字段)"]
    E --> F["阶段 06: 24h 短期基座建模<br/>M3 + T3 混合增强 + LGB_rich 单模锁定<br/>白天 92.96% / 全站 93.52% + 严格 OOF"]
    F --> G["阶段 07: 4h 超短期精修与终验<br/>锁定 2 参数晴空缩放 U2 + 余弦收尾 (15m 95.22%)<br/>36天 Holdout 解封验收全线达标"]
```

---

## 3. 目录结构与数据资产

```text
norak-lab-solar-forecast/
├── config/
│   └── config.yaml                     # 全局配置：坐标、7台活跃机、气象白名单、CV折与评测分母
├── src/norak_solar/                    # 轻量核心逻辑库（离线实验与线上推理 100% 共用）
│   ├── config.py                       # 根目录识别、配置加载、UTF-8-SIG CSV 统一读写、中文字体
│   ├── weather.py                      # 统一 15min 网格、pvlib 天文基准、-37.5m/-30m 气象升频对齐
│   ├── capacity.py                     # 按日因果 10× 电流修复、V_25C 限电识别、Channel A 硬件装机估计
│   ├── features.py                     # F0/F1/F2/F3 与 Clean23 特征注册表、Faiman 温度代理特征
│   ├── evaluation.py                   # 双口径可配置评测、四步物理后处理、日级 Bootstrap、3大基线
│   ├── modeling.py                     # 零泄漏早停重训引擎、M1/M2/M3、LGB/CB/XGB、T3 混合、24h 注册表
│   └── ultrashort.py                   # 连续 24h OOF、4h 因果残差特征、U2 晴空缩放指数衰减、U3 与 4h 注册表
├── tests/                              # 31 项 pytest 回归测试：锁死因果防线、跨夜插值、多 horizon 站级聚合与双模型注册表往返
├── data/
│   ├── raw/                            # 原始只读数据（8 台逆变器 .csv.gz + 场站环境传感器 .csv）
│   ├── external/                       # Open-Meteo ECMWF IFS 9km/0.25° 历史预报存档 (.csv)
│   ├── interim/                        # 4 张完全解耦的纯单源 15min 对齐表（astro / weather_day1 / weather_day0 / inverters）
│   └── processed/                      # 下游必用最终宽表、日度容量、严格 24h OOF 与实验产物
├── docs/                               # 7 阶段完整设计文档与可视化图表 (docs/figures/fig01~24)
├── notebooks/                          # 7 阶段薄 Notebook（调用 src/norak_solar/，兼容 Colab）
├── models/                             # 模型注册表目录 (models/registry/{model_24h, model_4h}/ 均已注册验收)
└── pyproject.toml & uv.lock            # uv 虚拟环境与依赖锁文件
```

---

## 4. 七阶段文档与实施进度总览

建议新接触项目的同学按 **01 → 07** 顺序阅读文档与对应 Notebook：

| 阶段 | 设计与分析文档 | 实验 Notebook | 当前状态与核心结论 |
| :---: | :--- | :--- | :--- |
| **01** | [01_station_data_overview.md](docs/01_station_data_overview.md) | [01_colab_setup.ipynb](notebooks/01_colab_setup.ipynb) | **已完成**：明确场站概况、统一代号与指标总字典（`B*/F*/M*/T*/U*`）、多源数据字典；31 项回归测试全绿 |
| **02** | [02_eda_analysis_report.md](docs/02_eda_analysis_report.md) | [02_comprehensive_eda.ipynb](notebooks/02_comprehensive_eda.ipynb) | **已完成**：完成断档审计、+45m 相位滞后诊断、传感器体检、电气变点与 10× Bug 溯源（`fig01~08`） |
| **03** | [03_data_cleaning_and_preprocessing.md](docs/03_data_cleaning_and_preprocessing.md) | [03_data_cleaning_and_preprocessing.ipynb](notebooks/03_data_cleaning_and_preprocessing.ipynb) | **已完成**：IFS 9km 升频对齐（阻断跨夜 $k_t$ 插值）、故障/午间待机/异常零日精细清洗与稳定化 Channel A 因果装机（`fig10~13`） |
| **04** | [04_evaluation_and_baselines_plan.md](docs/04_evaluation_and_baselines_plan.md) | [04_evaluation_framework_and_baselines.ipynb](notebooks/04_evaluation_framework_and_baselines.ipynb) | **已完成**：在 IFS 9km Day-1 6 折 CV 上锁定 3 大基线（`B0=87.84%`、`B1=91.77%`、4h 交叉点 `105~135m` 与按 `(issue_time, timestamp)` 真实站级聚合，`fig14~15`） |
| **05** | [05_feature_engineering_plan.md](docs/05_feature_engineering_plan.md) | [05_feature_engineering_ablation.ipynb](notebooks/05_feature_engineering_ablation.ipynb) | **已完成**：完成 `F0→F3` 消融与剪枝，锁定 23 维 `Clean23`（白天 **`92.82%`** / 全天 **`94.99%`**，较 `B1` **`+0.98 pp`**、RMSE 技巧分 `7.26%`，`fig16~17`） |
| **06** | [06_24h_modeling_plan.md](docs/06_24h_modeling_plan.md) | [06_24h_modeling_architecture_benchmark.ipynb](notebooks/06_24h_modeling_architecture_benchmark.ipynb) | **已完成**：锁定 **`M3 + T3 (Day-0/Day-1 1:1 混合) + LightGBM (LGB_rich)`** 单模（白天 **`92.96%`** / 全天 **`95.09%`** / 全站 540kW **`93.52%`**，较 `B1` **`+1.11 pp`**、RMSE 技巧分 **`8.70%`**，`fig18~20`），已产出严格 OOF 与 `models/registry/model_24h/` |
| **07** | [07_4h_ultrashort_term_plan.md](docs/07_4h_ultrashort_term_plan.md) | [07_4h_ultrashort_term_forecasting.ipynb](notebooks/07_4h_ultrashort_term_forecasting.ipynb) | **已完成（全工程验收结项）**：锁定 2 参数晴空缩放 **`U2` + `h=12..16` 余弦零跳变收尾**（`15m 95.22%` / `1h 94.43%` / `all_4h 93.56%` / 540kW 严格单调 `95.82%→93.63%`，`h=16→17` 跳变 `0.00 kW`），已注册 `models/registry/model_4h/`；**36 天 Holdout 盲测验收**：24h 白天 **`93.97%`**（480kW `94.22%`，RMSE 技巧分 `9.57%`），4h `15m` 白天 **`96.10%`** / 全天 **`97.52%`**（`fig21~24`） |

---

## 5. 快速开始

### 本地环境（`uv` + Python 3.12）

```bash
# 1. 创建/同步虚拟环境
uv sync --python 3.12

# 2. 运行全部 31 项单元测试，验证环境、因果防线、多算法与双模型注册表正常
.venv/bin/pytest -v

# 3. 启动 Jupyter Lab（或在 IDE 中直接选用 .venv 内核运行 notebooks/01~07）
uv run jupyter lab
```

### Google Colab 环境

1. 将仓库放置在 Google Drive 根目录 `MyDrive/norak-lab-solar-forecast/`；
2. 打开 [`notebooks/01_colab_setup.ipynb`](notebooks/01_colab_setup.ipynb) 并顺序执行：Notebook 会自动挂载 Drive、将 `src/` 加入 `sys.path` 并完成自检。
