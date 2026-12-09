# 第 6 阶段：24 小时（96 步）短期基座模型架构与训练方案（待执行）

> **承上启下**：
> - **上游输入**：第 5 阶段锁定的 23 维特征清单 [`data/processed/selected_features_24h.json`](../data/processed/selected_features_24h.json)（`Clean23`）、Day-1 主评测基表 [`data/processed/modeling_base_day1_15min.csv`](../data/processed/modeling_base_day1_15min.csv)、Day-0 近端基表 [`data/processed/modeling_base_15min.csv`](../data/processed/modeling_base_15min.csv) 与日度硬件容量表 [`daily_station_health_and_capacity.csv`](../data/processed/daily_station_health_and_capacity.csv)。
> - **核心代码**：[`src/norak_solar/modeling.py`](../src/norak_solar/modeling.py) & [`src/norak_solar/evaluation.py`](../src/norak_solar/evaluation.py)。
> - **计划 Notebook**：`notebooks/06_24h_modeling_architecture_benchmark.ipynb`（待审阅确认后启动实施）。
> - **下游衔接**：本阶段输出的严格 6 折 OOF 预测（`data/processed/oof_24h_base_day1.csv`）将作为 [`docs/07_4h_ultrashort_term_plan.md`](07_4h_ultrashort_term_plan.md) 中 4h 超短期残差模型的无泄漏底座。

---

## 1. 统一训练范式与防泄漏纪律

所有候选架构与算法均共享同一套底层训练、标签标准化与后处理接口，确保横向对比 100% 公平：

### 1.1 简洁解耦的训练目标函数（等权 MSE）

模型仅在 **干净白天未限电样本**（`is_valid_train == True` 且 `is_night == False`）上训练，直接最小化硬件标准化功率 $y_{\text{norm}} = P / C_{\text{eff,segment}}$ 的 **等权均方误差（MSE / L2）**：

$$\mathcal{L} = \frac{1}{N} \sum_{(i, t)} \big(\hat{y}_{\text{norm}, i}(t) - y_{\text{norm}, i}(t)\big)^2$$

- **为什么要将训练损失与业务考核分母解耦？** 训练阶段的核心任务是精准学习“气象与太阳几何 → 单位装机出力率”的客观物理映射；考核分母（铭牌容量 / 有效装机 / 在线容量）属于可配置的业务核算规则，不应扭曲底层物理拟合。
- **折内段恒定容量标签（`compute_fold_train_segment_capacity`）**：每个外层训练折内，仅用 `date <= fold.train_end` 的历史数据取各 `topo_segment_id` 硬件段中位容量做分母标准化，既消除变点初期的滚窗噪声，又严格保证零跨折泄漏。

### 1.2 防泄漏“时序内层早停 + 1.15× 全量重训”策略

1. 在每个外层训练折内，按完整自然日切出 **最后 15%（至少 14 天）** 作为纯时序内层验证集，确定早停最优树数 `best_iteration`（或超参组合）；
2. 将迭代次数按约 $1 / 0.85 \approx 1.15\times$ 温和放大，在 **100% 外层训练折** 上重训最终折模型，再预测外层验证折产出严格 **折外预测（OOF）**——既不偷看外层验证折，又不白白浪费紧邻验证窗的最近半个月季节数据；
3. 外层验证折全部经统一 **四步物理后处理**（非负 → 乘 Channel A 因果装机 $C_{\text{eff}}$ → 限电削顶 $P_{\text{clip}}$ → 1.15× 铭牌上限与夜间精确归零）还原为 kW 并评测。

---

## 2. 三步递进式建模实验路线（避免组合爆炸）

### 第一步：数据共享架构对比（`M3` vs `M1` vs `M2a` vs `M2b`）

第 5 阶段已揭示：全局模型 `M3` 在限电样本稀疏的 `南-1` 上暴打单机 `M1` `+2.14 pp`，但在停车场 `南-2/南-3/北-5` 上 `M1` 略优 `0.08 ~ 0.30 pp`。因此第一步在固定 LightGBM + `Clean23` 下对比四套共享粒度（已在 `src/norak_solar/modeling.py` 内置支持）：

| 架构代号 | 建模粒度 | 模型数量 | 工程与统计权衡 |
| :---: | :--- | :---: | :--- |
| **`M3`（全局共享）** | 全厂 7 台活跃机合并（含 `station_id / area_group / inverter_model`） | **1** | 7 倍训练样本池，抗冷启动与限电稀缺能力最强，运维最简 |
| **`M1`（单机独立）** | 7 台活跃机各自独立拟合（自动剔除静态 ID 列，另对比去/留 `day_of_year`） | 7 | 零跨机干扰，但对新变点（如 `楼顶-3` 10-23 增容）与 `南-1` 极度脆弱 |
| **`M2a`（区域 2 组）** | `楼顶 3 机 (1min 高信噪比)` vs `停车场 4 机 (5.3min 粗采样)` | 2 | 隔离不同采样频率与安装环境的微气候/遮挡差异，同时保留组内样本共享 |
| **`M2b`（机型+区域 4 组）** | `楼顶120kW` / `楼顶150kW` / `停车场南` / `停车场北` | 4 | 细粒度折中方案，检验进一步拆分是否优于 `M2a / M3` |

- **选型原则**：若复杂分组（`M2a / M2b`）相对全局 `M3` 的 6 折白天提升 `< 0.10 pp` 或 95% CI 未显著 > 0，则坚持运维最简洁的 **`M3`**。

### 第二步：训练气象源领域适配对照（解决“实况训练 vs 预报推理” Domain Gap）

在第一步胜出架构上，统一以 **`IFS 9km Day-1` 真实 ~24h 预报** 为主榜验证集（同步记录 `IFS 9km Day-0` 近端表现），对比三套训练策略：

| 策略代号 | 训练集气象输入 | 核心机理与预期收益 |
| :---: | :--- | :--- |
| **`T1`（纯 Day-0 训练）** | 全历史 `modeling_base_15min.csv`（0~6h 近实况） | 特征噪声最小、物理映射最锐利，但在真实 24h 预报上可能因缺乏“预报收缩（Shrinkage）”而过自信 |
| **`T2`（纯 Day-1 训练）** | 全历史 `modeling_base_day1_15min.csv`（~24h 预报） | 与第 5 阶段口径一致，让树模型直接学会针对 EC 预报误差的统计最优平滑 |
| **`T3`（Day-0 + Day-1 混合增强训练）** | 同一历史时间点同时拼接 Day-0（代表近端 0~6h）与 Day-1（代表远端 12~24h）样本 | **最贴近 15 分钟滚动 24h 全视野需求**：用同一模型同时适配未来第 1 小时近端高精度与第 24 小时远端平滑性 |

### 第三步：多算法族横向对比、轻量调优与融合裁决

锁定最优架构与训练气象策略后，在本地或 Google Colab 上横向对比三大梯度提升树算法族（CatBoost / XGBoost 将在启动第 6 阶段时通过 `uv add catboost xgboost` 或 Colab 按需安装）：
1. **`LightGBM`**：叶生长树，原生支持高基数类别最优分裂，CPU 推理极快（默认主线）；
2. **`CatBoost`**：对称决策树（Oblivious Trees）对 `station_id × solar_elevation × solar_azimuth × day_of_year` 交叉特征天然抗过拟合，面对真实气象预报噪声输出更平滑；
3. **`XGBoost`（`hist` 模式）**：层级生长树，提供结构多样性；
4. **轻量融合准入规则**：仅当 `LightGBM + CatBoost` 简单加权融合在 6 折 CV 上满足 **日级 Bootstrap 95% CI > 0 且白天准确率提升 $\ge +0.10\text{ pp}$** 时才采用融合；否则坚持单模型上线以降低维护复杂度。

---

## 3. 阶段交付产物与线上接入规范

1. **离线产物（全部 CSV + 注册表）**：
   - `data/processed/oof_24h_base_day1.csv` & `oof_24h_base_day0.csv`：最优 24h 基座模型的严格 6 折 OOF 预测（直接供第 7 阶段训练 4h 残差模型，**严禁使用训练集内 In-Sample 预测**）；
   - `models/registry/model_24h/`：锁定的 24h 生产模型权重、特征顺序元数据与校准参数；
2. **商业 EC HRES 线上部署要点**：
   - 仅需商业接口推送 **`ssrd`、`tcc`、`t2m`、`ws10m`** 四个核心字段；
   - 上线首日即开启商业预报快照归档（`data/external/live_hres_snapshots/`），并在前 7~14 天运行 `scan_phase_shifts()` 复核相位偏移；
   - Channel A 硬件装机日常追踪直接复用本地缓存的昨日 HRES 0~6h 预报与现场直流遥测，**零外部 API 依赖**。

---

**下一步阅读**：请继续阅读 [`docs/07_4h_ultrashort_term_plan.md`](07_4h_ultrashort_term_plan.md)，查看 4h 超短期残差精修模型如何与 24h 基座无缝协同，以及最终解封 36 天独立测试集 Holdout 的验收流程。
