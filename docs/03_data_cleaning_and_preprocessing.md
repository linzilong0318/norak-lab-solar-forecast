# 第 3 阶段：多源数据清洗、气象升频对齐与 Channel A 硬件装机标准化

> **承上启下**：
> - **上游输入**：[`data/raw/`](../data/raw/)（逆变器与传感器原始文件）+ [`data/external/`](../data/external/)（Open-Meteo ECMWF IFS 9 km / 0.25° 历史预报 `.csv` 存档）。
> - **核心代码**：[`src/norak_solar/weather.py`](../src/norak_solar/weather.py)、[`src/norak_solar/capacity.py`](../src/norak_solar/capacity.py)、[`src/norak_solar/config.py`](../src/norak_solar/config.py)。
> - **配套 Notebook**：[`notebooks/03_data_cleaning_and_preprocessing.ipynb`](../notebooks/03_data_cleaning_and_preprocessing.ipynb)（产出 `fig10 ~ fig13` 及全套 `.csv` 资产）。
> - **回归防线**：[`tests/test_alignment.py`](../tests/test_alignment.py) & [`tests/test_causality.py`](../tests/test_causality.py)。
> - **下游衔接**：导出的双气象建模基表（`dataset_15min_day0_initial.csv` 与 `dataset_15min_day1_forecast.csv`）直接输入 [`docs/04_evaluation_and_baselines_plan.md`](04_evaluation_and_baselines_plan.md)。

---

## 1. 统一时间网格与多源时间戳精确对齐规范

### 1.1 全局唯一目标时间轴定义

全项目所有 15 分钟数据表严格对齐至同一基准网格（`2025-01-01 00:00:00 ~ 2026-11-30 23:45:00`，共 `67,104` 个时间步）：
- **标注约定**：北京时间（`UTC+08:00`），**左端点标注（Left-Labeled）、左闭右开区间 `[t, t + 15min)`**；
- **物理中点**：时间戳 `t` 所代表区间的物理几何中点恒为 **`t + 7.5 min`**；
- **示例**：`2026-06-01 12:00:00` 严格表示 `[12:00:00, 12:15:00)` 这 15 分钟的平均功率与平均气象条件（物理中点 `12:07:30`）；每个自然日恰好为 `00:00 ~ 23:45` 共 96 个点，与业务 15 分钟滚动预测天然吻合。

### 1.2 为什么通量偏移 `-37.5 min`、状态量偏移 `-30.0 min`？（公式推导）

新手最常问的问题是“为什么气象对齐要减 37.5 分钟？”。推导非常直观：
1. **辐射/降水等小时平均通量（`ssrd, tp, sf`）**：在 ECMWF IFS / Open-Meteo 规范中，整点标签 `H:00` 实际记录的是 **前一小时 `[H - 1:00, H:00]` 的平均值**，其物理中点在 **`H - 30.0 min`**。
   为了让它与左对齐 15 分钟网格（时间戳 `t` 的物理中点在 **`t + 7.5 min`**）在物理时间上完全重合，须满足：
   $$t + 7.5\text{ min} = H - 30.0\text{ min} \quad \Longrightarrow \quad t = H - 37.5\text{ min}$$
2. **气温/气压/风速/云量等状态量（`t2m, sp, rh, ws10m, tcc`）**：结合清洗后的场站实测气温与气压做双变量相位扫描，在 **`-30.0 min`** 处同步达到相关系数峰值（气温 `r = 0.9856`，气压 `r = 0.9939`）。
3. **场站环境传感器**：原始时间戳为右端点标注 `(t - 15m, t]`（中点 `t - 7.5 min`），整体前移 **`-15.0 min`** 即转为左端点标注 `[t, t + 15m)`。
4. **`pvlib` 天文几何基准**：直接在精确坐标 `(31.024458°N, 121.154053°E)` 的每个格子中点 **`t + 7.5 min`** 计算太阳高度角 `solar_elevation`、方位角 `solar_azimuth` 与 Ineichen 理论晴空水平总辐照 `cs_ghi`（天文表仅保留这 3 个下游真正使用的量 + `is_daytime_astro`），实测与基准机 `停车场南-3号` 太阳正午误差仅 `-0.45 分钟`。

### 1.3 晴空指数 $k_t$ 物理升频插值公式（`ssrd` 1h → 15min）

若直接对 1 小时辐照 `ssrd` 做线性插值，在日出、日落和正午弧顶处会“削平”太阳余弦弧线。本项目采用光伏气象标准 **晴空指数（Clear-Sky Index）升频法**：

1. **计算小时平均理论晴空辐照**：对 15 分钟 `cs_ghi` 取前一小时 4 步均值 $\overline{\text{GHI}}_{\text{cs}}(H) = \frac{1}{4}\sum_{k=1}^{4} \text{cs\_ghi}(H - 15k\text{ min})$；
2. **计算小时晴空透射率**：在光照充足整点（$\overline{\text{GHI}}_{\text{cs}}(H) > 25\text{ W/m}^2$），定义：
   $$k_t(H) = \operatorname{clip}\!\left(\frac{\text{ssrd}(H)}{\overline{\text{GHI}}_{\text{cs}}(H)},\; 0,\; 1.30\right)$$
3. **时间节点归位并升频**：将 $k_t(H)$ 锚定在 **`H - 37.5 min`**，在 15 分钟网格上做有界线性插值（`limit=12`，不跨长缺失段硬插）得到 `kt_ec(t)`；
4. **乘回 15 分钟理论晴空弧线**：
   $$\text{ssrd}_{kt}(t) = \begin{cases} k_t(t) \cdot \text{cs\_ghi}(t), & \text{cs\_ghi}(t) > 0 \\ 0.0, & \text{cs\_ghi}(t) \le 0 \end{cases}$$

> **缺失红线**：当原始小时气象序列本身缺失时，`ssrd_kt` 与 `kt_ec` 严格保留 `NaN` 并置位 `is_ec_ssrd_missing = True`，绝不静默填零。同时严格屏蔽非商业白名单字段（不保留 `lcc / mcc / hcc` 与 `direct / diffuse`）。

![多源 ECMWF IFS 9km 相位对齐与晴天曲线验证](figures/fig10_timestamp_alignment_verification.png)

> [!IMPORTANT]
> **未来接入线上商业 EC HRES API 的必检步骤**：上线前取连续 7~14 天实时推送数据，调用 `norak_solar.weather.scan_phase_shifts()` 复核整点 `H:00` 辐射属于前一小时均值（`-37.5 min`）、后一小时均值（`+22.5 min`）还是整点瞬时值（`-7.5 min`），确保线上与离线零相位差。

### 1.4 场站环境传感器口径核验与微气候标定

- **辐射口径不兼容证实**：对齐后晴天正午 `Sensor_total_solar_radiation / ssrd_kt` 中位数高达 `1.620×`（且存在 `2000 W/m²` 饱和截断），证明传感器辐射与 EC `ssrd` 标定完全不同，**不可混用**；
- **清洗与热岛常值标定**：丢弃损坏的湿度列，过滤温度超限 `[-15, 50] °C`（505 条）与气压超限 `[95, 106] kPa`（432 条），前移 `-15 min` 后仅在内存中使用（不再落盘冗余中间表），并标定园区相对 ECMWF IFS 9 km 的 **白天热岛温差常数 `+2.08 °C`**（全天 `+2.14 °C`），写入 `config.yaml` 供 Faiman 组件温度代理特征使用。

---

## 2. 7 台活跃逆变器清洗与 Channel A 硬件装机标准化

本阶段核心难题是：**如何不依赖人工维护台账、且严格不偷看未来数据，把每台逆变器随实验变化的真实装机容量 $C_{\text{eff}}$ 与限电削顶上限 $P_{\text{clip}}$ 分离出来？**

我们设计了完全基于底层直流电气遥测的 **Channel A 严格因果硬件状态追踪体系**（所有当日 $d$ 估计仅允许使用 **`<= d - 1`** 日的历史遥测，杜绝任何 `.bfill()` 或未来前瞻，由 [`tests/test_causality.py`](../tests/test_causality.py) 逐比特锁死）。

### 2.1 楼顶 `10×` 电流采集 Bug 自动修复（按自然日因果判定）

在加载楼顶 1/2/3 号逆变器 1 分钟原始数据时，调用 `fix_rooftop_10x_current_bug()` 扫描全部 24 路 `PV1~PV24 电流(A)`。全站历史**正常**单串电流最大值仅 `17.6 / 18.5 / 18.0 A`（楼顶-1/2/3），而 10× 故障期即使阴雨天单日峰值也有 `27~33 A`，因此以 **`25 A`** 为单日判据：

- **按自然日独立判定**：当日任意通道最大电流 `> 25 A`，则当日全部 24 路电流统一除以 `10.0`。判定只依赖当天自身数据，**不需要知道故障窗何时结束**，因此线上按日增量更新时与离线 100% 一致（早期版本用整段 `bug_start ~ bug_end` 窗口，线上拿不到未来 `bug_end`，已废弃）；
- **`楼顶-2号`**：`2026-04-23 ~ 2026-06-12` 共 `51` 个故障日，最大电流 `184.5 A → 18.45 A`；
- **`楼顶-3号`**：`2026-04-23 ~ 2026-06-12` 共 `51` 个故障日，最大电流 `185.2 A → 18.52 A`。

> [!NOTE]
> 按日判定的已知代价：故障起止当天（`04-23` 上午 10:26 前、`06-12` 11:10 后）本来正常的小电流也会被一并 ÷10。这些时段电流很小或处于早晚，仅影响当日个别分钟的 `sum_pv_current_a`；Channel A 的组串当量使用 `10:00~13:59` 的 P90，对这两天的影响已在拓扑重置审计中核查，可忽略。

### 2.2 温度补偿母线电压 $V_{25^\circ\text{C}}$ 与主动限功率识别

当逆变器执行主动限功率/防逆流控制（如 `停车场南-1号`）时，MPPT 会主动抬升直流电压逼近开路电压 $V_{oc}$ 以压低电流。然而，晶硅电池片开路电压本身会随冬季低温自然升高（温度系数约 `-2.2 V/°C`），直接用原始电压设阈值会在冬季误伤正常机组。

因此引入 **标准 25°C 温度补偿直流电压**：

$$V_{25^\circ\text{C}}(t) = V_{\max}(t) + 2.2 \cdot \big(T_{2m}(t) - 25.0\big)$$

- **物理含义**：把冬季低温下自然虚高的母线电压折算回 25°C 标准环境下的等效电压；
- **逐点限电判定规则**（仅对停车场机型启用）：当 **`V_25C > 660 V`** 且 **`P > 0.5 kW`** 且 **`solar_elevation > 5°`** 时，判定该 15 分钟格处于主动限功率削顶状态（`is_curtailed_point = True`）；
- **实证精度**：在全程未限电的基准机 `停车场南-3号` 上，全年四季误报仅 **6 / 53,088 点（`0.01%`）**；同时在 `停车场南-1号` 上精准捕获 **12,633 个** 限电削顶点！

### 2.3 Channel A 硬件段常数 $C_{\text{eff}}$ 与施密特滞回削顶 $P_{\text{clip}}$

为了确保 **楼顶与停车场拥有完全统一的物理语义**（$C_{\text{eff}}$ 只反映硬件装机拓扑，不吸收冬夏遮挡季节波动——季节与遮挡交由模型特征学习），按两类硬件特征分别设计：

1. **楼顶 3 台（具备 24 路 PV 组串电流）**：
   - 每日筛选正午晴亮时段，取 Top-3 健康组串电流 P90 的中位数作为单串参考电流 $I_{\text{ref}}(d)$，将全部 24 路有效组串（P90 > 1.0 A）归一化求和，得到对天气与季节高度不变的 **等效满流组串当量**：
     $$N_{\text{eq}}(d) = \sum_{j=1}^{24} \operatorname{clip}\!\left(\frac{I_{j,\text{P90}}(d)}{I_{\text{ref}}(d)},\; 0,\; 1.15\right)$$
     该公式自动将 `楼顶-3号` 弱串 `PV13` 折算为 ~0.35 串；
   - 当昨日等效组串数较前值跳变 `>= 0.7` 串时触发硬件拓扑段切换（`topo_segment_id + 1`），并以高太阳角晴天（`elev >= 25°`, `ssrd >= 350`, `kt >= 0.55`）因果扩展中位数估算单串标准容量 $k_{\text{str}}(d)$，最终得到 $\hat{C}_{\text{eff,A}}(d) = N_{\text{eq}}(d-1) \cdot k_{\text{str}}(d-1)$，实现 **T+1 零延迟响应**。

2. **停车场 4 台（仅 2 路 MPPT 电压/电流）**：
   - **拓扑变点检测（冬季防误触发保护）**：在未限电且高太阳角日，综合监测温度补偿电压跳变（`> 15%`）、MPPT1 电流占比 $I_1/(I_1+I_2)$ 突变（夏季阈值 `> 7%`，冬季低高度角 `day_max_elev < 45°` 放宽至 `> 12%` 以防车棚局部遮挡引发旁路二极管误报）以及晴亮日等效出力连续 5 日偏移 `> 35%`。触发重置时递增 `topo_segment_id`；
   - **拓扑段内硬件常数容量**：仅收集高太阳角晴亮无遮挡日（`day_max_elev >= 45°`）的观测容量计算段内因果扩展中位数，确保冬季月均 $C_{\text{eff}}$ 保持水平恒定（`南-2` 重构后全年稳在 `19.0 ~ 19.8 kW`，`南-3` 全年稳在 `20.9 ~ 21.6 kW`，**零冬季误重置**）；
   - **施密特滞回限电状态机（专治 `南-1` 削顶解耦）**：统计昨日高光点削顶比例 `curt_frac`：
     - 进入限电态：连续 2 日 `curt_frac >= 0.30`；退出限电态：连续 5 日 `curt_frac <= 0.05`；
     - **限电期间严格锁定底层硬件装机斜率 $C_{\text{eff}}$**（`南-1` 全程稳锁 `~22.3 kW`），绝不让平顶低功率拉低 $C_{\text{eff}}$，同时用近 7 个限电日削顶点 P90 因果追踪削顶上限 $\hat{P}_{\text{clip,A}}$（精准追踪 `34.50 kW → ~3.2 kW → ~10.3 kW`）。

3. **标准化功率与起报日防跨午夜因果映射**：
   - 定义硬件标准化功率（无量纲标幺值）：
     $$y_{\text{norm}}(t) = \frac{P(t)}{\hat{C}_{\text{eff,A}}(d)}$$
   - 配套提供 `compute_fold_train_segment_capacity()`（训练折内取段恒定中位数去噪，绝不看验证折）与 `attach_issue_date_causal_capacity()`（线上/4h 滚动推理严格按 `issue_date` 映射 `<= issue_date - 1` 容量，彻底阻断跨午夜偷看）。

![7 台活跃逆变器 Channel A 严格因果硬件装机与削顶上限追踪全景](figures/fig11_rooftop_10x_bug_and_channel_a_capacity.png)

![Channel A 硬件容量标准化跨工况拉齐与南-1 削顶解耦验证](figures/fig13_standardized_power_comparison.png)

---

## 3. 夜间补零、三档质量掩码与 7 台活跃机清洗审计

严格区分 **夜间自然停报** 与 **白天异常停运**：
- **夜间（`solar_elevation <= 0°`）**：休眠机型的空值显式补 `0.0 kW`（标记 `is_night_zero_filled = True`）；
- **白天（`solar_elevation > 0°`）**：**绝不对采集空白补零**，细粒度标记单机缺失 `is_raw_missing`、故障状态 `is_fault_status`、楼顶 3 机共享网关断联 `is_rooftop_gateway_outage`、全站停运 `is_site_outage`、异常零日 `is_abnormal_zero_day` 与主动削顶点 `is_curtailed_point`。

由此派生出三档用途分明的布尔掩码：
- **`is_valid_train`（最严格干净训练掩码）**：剔除所有缺失、故障、网关/全站停运、异常零日、气象缺失、主动限电削顶点及 `power_norm > 1.8` 极值——确保模型仅从物理映射纯净的样本学习；
- **`is_valid_eval_net`（净运行主评估掩码）**：**保留全部主动限电削顶点**（完整检验 `南-1` 限电削顶后的端到端预测精度），仅剔除数采断联、设备故障、停运与气象缺失；
- **`is_valid_eval_all`（全量自然日评估掩码）**：仅排除原始功率与气象缺失。

| 逆变器 (额定 / 机型) | 15m 总格数 | 夜间补零格数 | 白天缺失格数 | 白天故障格数 | 削顶点数 | 训练白天占比 | 净评估白天占比 | 硬件 $C_{\text{eff}}$ 范围 (末期 kW) | 末期 $P_{\text{clip}}$ (kW) | 训练 `norm` P95 | 拓扑重置次 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`停车场南-1号`** (30kW) | 55,968 | 26,561 | 341 | 779 | **12,633** | 52.3% | 96.1% | `20.8 ~ 23.0` (**22.27**) | **10.12** | 0.420 | **0** |
| **`停车场南-2号`** (30kW) | 55,968 | 26,545 | 294 | 236 | 79 | 97.9% | 98.1% | `14.7 ~ 23.4` (19.01) | 34.50 | 0.902 | **1** |
| **`停车场南-3号`** (30kW) | 53,088 | 24,937 | 247 | 233 | **6** | 98.2% | 98.2% | `20.9 ~ 22.3` (20.92) | 34.50 | 0.892 | **0** |
| **`停车场北-5号`** (30kW) | 52,800 | 24,791 | 1,624 | 193 | 50 | 93.0% | 93.3% | `2.6 ~ 28.2` (9.15) | 34.50 | 0.931 | **4** |
| **`楼顶-1号`** (120kW) | 56,352 | 26,155 | 4,762 | 206 | 0 | 82.8% | 82.8% | `56.2 ~ 109.9` (67.81) | 138.00 | 0.845 | **7** |
| **`楼顶-2号`** (150kW) | 43,008 | 1,974 | 3,063 | 294 | 0 | 84.3% | 84.3% | `45.4 ~ 125.1` (93.20) | 172.50 | 0.814 | **7** |
| **`楼顶-3号`** (150kW) | 43,008 | 2,916 | 3,628 | 0 | 0 | 82.6% | 82.6% | `64.5 ~ 110.6` (101.11) | 172.50 | 0.825 | **8** |
| **7 台活跃机合计** | **360,192** | **133,879** | **13,959** | **1,941** | **12,768** | **155,496 格** | **168,281 格** | — | — | — | — |

![7 台活跃逆变器白天质量掩码构成审计](figures/fig12_quality_masks_and_cleaning_audit.png)

---

## 4. 全部清洗产物 CSV 资产字典

所有产出表均采用 **UTF-8 with BOM (`.csv`)** 落盘，可直接用 Excel、VS Code 或 `norak_solar.read_table()` 打开查验：

### 4.1 单源中间表（`data/interim/`，4 张互不耦合）

天文、天气、逆变器各自独立保存，只在最终输出时才按 `timestamp` 合并：

| 文件名 | 维度 | 说明 |
| :--- | :---: | :--- |
| `astro_15min.csv` | `67,104 × 5` | 纯天文：`solar_elevation`、`solar_azimuth`、`cs_ghi`、`is_daytime_astro` |
| `weather_day1_15min.csv` | `67,104 × 14` | 纯 Day-1 真实预报（`2025-10-01` 起为原生 9 km，其前及 17 天非辐射缺口由 0.25° 衔接，含 `is_ifs025_fallback` 标志） |
| `weather_day0_15min.csv` | `67,104 × 13` | 纯 Day-0 近端初始场（9 km，0~6h） |
| `inverters_15min.csv` | `360,192 × 38` | 7 台活跃机干净功率、直流遥测、因果装机/削顶与三档质量掩码 |

### 4.2 最终产物（`data/processed/`，只放下游必用的表）

| 文件名 | 维度 | 用途说明 |
| :--- | :---: | :--- |
| **`dataset_15min_day1_forecast.csv`** | **`360,192 × 55`** | **主建模与主评测宽表**：逆变器 + 天文 + **Day-1 真实预报**（第 4~7 阶段唯一主榜输入） |
| **`dataset_15min_day0_initial.csv`** | **`360,192 × 54`** | **近端对照宽表**：逆变器 + 天文 + **Day-0 初始场**（量化预报时效退化、第 6 阶段领域适配） |
| `station_daily_capacity.csv` | `3,752 × 29` | 每日每台机 Channel A 因果容量 `c_eff_channel_a_kw`、削顶 `p_clip_channel_a_kw` 与 `topo_segment_id` |
| `cleaning_metadata.json` | — | 清洗策略、10× Bug 审计与微气候热岛偏置（`+2.078 °C`）机器可读摘要 |

> 命名规则：`dataset_<粒度>_<气象来源>.csv`，气象来源写在文件名里（`day1_forecast` = 提前约 24h 的真实预报；`day0_initial` = 0~6h 近实况初始场），避免把近端对照表误认为主表。

#### 最终宽表核心字段分组速查

| 字段分组 | 核心列名 |
| :--- | :--- |
| **主键与静态属性** | `timestamp`, `date`, `station_id`, `device_id`, `area_group`, `inverter_model`, `rated_kw` |
| **功率与采样质量** | `active_power_kw`, `power_norm`, `n_raw_samples` |
| **Channel A 遥测与因果装机** | `pv_input_power_kw`, `sum_pv_current_a`, `dc_ac_eff`, `pv_max_v`, `pv_max_v_25c`, `pv1/2_v`, `pv1/2_i`, `mppt1/2_kw`, `topo_segment_id`, `eff_string_eq_causal`, `active_string_count_causal`, `c_eff_channel_a_kw`, `p_clip_channel_a_kw`, `is_curtailment_regime_causal` |
| **三档质量与异常掩码** | `is_night`, `is_raw_missing`, `is_night_zero_filled`, `is_fault_status`, `is_rooftop_gateway_outage`, `is_site_outage`, `is_abnormal_zero_day`, `is_curtailed_point`, `is_valid_train`, `is_valid_eval_net`, `is_valid_eval_all` |
| **精确天文基准** | `solar_elevation`, `solar_azimuth`, `cs_ghi`, `is_daytime_astro` |
| **商业白名单气象** | `ssrd_kt`, `ssrd_lin`, `kt_ec`, `tp_lin`, `sf_lin`, `t2m_c`, `sp_kpa`, `rh`, `ws10m`, `tcc`, `is_ec_weather_available`, `is_ec_ssrd_missing`（Day-1 表额外含 `is_ifs025_fallback`） |

---

**下一步阅读**：请继续阅读 [`docs/04_evaluation_and_baselines_plan.md`](04_evaluation_and_baselines_plan.md)，了解统一裁判体系、每一条数学公式的含义以及四大固定基线的完整计算流程与实测基准。
