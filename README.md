# norak-lab-solar-forecast

诺雅克实验中心光伏场站 **15 分钟颗粒度、未来 96 步（24 小时）滚动光伏功率预测**项目（`uv` 环境管理 + Notebook 交互式实验主线）。

## 场站基础信息

- **精确经纬度**：`31.024458°N, 121.154053°E`（上海松江，时区 `Asia/Shanghai`, UTC+08:00）
- **活跃建模逆变器（7 台）**：
  - 停车场机型（`parking_30kw`，30 kW）：`停车场南-1/2/3号`、`停车场北-5号`（注：`停车场北-4号` 自 `2026-01-22` 停更，暂忽略待与运维确认，原始文件保留归档）
  - 楼顶新机型（`rooftop_new_120kw`，120 kW）：`楼顶-1号`
  - 楼顶大机型（`rooftop_150kw`，150 kW）：`楼顶-2号`、`楼顶-3号`

## 目录结构

```text
norak-lab-solar-forecast/
├── config/
│   └── config.yaml                   # 场站经纬度、机型元数据与路径配置
├── data/
│   ├── raw/                          # 原始只读数据（按数据源分层归档）
│   │   ├── inverters/                # 8 台逆变器原始 .csv.gz 文件
│   │   ├── weather/                  # EC 历史气象观测原始 CSV
│   │   └── sensor/                   # 场站环境传感器原始 CSV
│   ├── interim/                      # 各数据源独立清洗与 15min 左对齐中间表 (.parquet)
│   ├── processed/                    # 最终干净建模基表、日度通道 A 容量表与元数据 (.parquet / .json)
│   └── external/                     # 预留外部数据（如未来第三方实时预报快照）
├── docs/                             # 带编号阶段文档与可视化图表 (docs/figures/)
├── notebooks/                        # 带编号阶段实验 Notebook（现阶段开发主线）
└── pyproject.toml & uv.lock          # uv 虚拟环境与依赖锁文件
```

## 快速开始（`uv` 本地环境）

```bash
# 1. 创建/同步 Python 3.12 虚拟环境
uv sync --python 3.12

# 2. 启动 Jupyter Lab（或直接在 IDE 中选择 .venv 作为 Notebook Kernel）
uv run jupyter lab
```
