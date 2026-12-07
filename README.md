# norak-lab-solar-forecast

太阳能光伏功率预测机器学习项目（适配 Google Drive + Google Colab 开发工作流）。

## 数据集说明 (`data/`)

仓库当前包含 8 个光伏电站的原始运行数据（`.csv.gz`，UTF-8 BOM，UTC+08:00）：

| 电站类别 | 文件示例 | 关键差异 |
| :--- | :--- | :--- |
| 停车场北/南（5 站） | `停车场南-1号光伏_*.csv.gz` | 18 列，`有功功率(W)`，含电网三相电流电压、`逆变器状态`（注：北-4号末列为 `总发电量(kWh)`，其余为 `当日发电量(kWh)`） |
| 楼顶-1号（1 站） | `楼顶-1号光伏_*.csv.gz` | 52 列，`有功功率(W)`，12 路 MPPT，24 路 PV 电流，含 `运行状态` |
| 楼顶-2号（1 站） | `楼顶-2号光伏_*.csv.gz` | 64 列，`有功功率(kW)`，6 路 MPPT，24 路 PV 电流/电压，含 `运行状态` |
| 楼顶-3号（1 站） | `楼顶-3号光伏_*.csv.gz` | 63 列，`有功功率(kW)`，6 路 MPPT，24 路 PV 电流/电压，无 `运行状态` 列 |

`src/data/loader.py` 已自动完成：
- UTF-8 BOM 解析与时间戳标准转换（`+08:00`）
- 功率单位统一（自动识别 `有功功率(W)` 与 `有功功率(kW)`，统一输出为 `active_power_kw`）
- 电站元数据解析与可选重采样（如 `15min`）

## 目录结构

- `config/config.yaml`: 全局配置（数据路径、重采样频率、特征工程与模型超参数）
- `data/`: 原始压缩数据集（只读）以及 `interim/`、`processed/`、`external/` 分层目录
- `notebooks/`: Colab 交互式开发与 EDA Notebook
- `src/`: 可安装 Python 工程包（`utils`、`data`、`features`、`models`、`evaluation`）
- `models/`: 模型检查点（`checkpoints/`）与序列化产物（`registry/`）
- `tests/`: 单元测试

## Google Colab 快速开始

1. 在 Colab 中打开 `notebooks/01_colab_setup_and_eda.ipynb`
2. 挂载 Google Drive 并进入仓库目录：
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   %cd /content/drive/MyDrive/norak-lab-solar-forecast
   ```
3. 安装项目依赖并运行测试：
   ```bash
   pip install -r requirements.txt
   pip install -e . --no-deps
   pytest -q
   ```
