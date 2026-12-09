"""零泄漏统一训练与 OOF 交叉验证引擎（支持 24h 模型 M1/M2a/M2b/M3 架构与跨天气源验证）。

四大核心防泄漏与工程纪律：
1. **损失函数与考核指标解耦**：直接优化硬件标准化功率 :math:`y_{\\text{norm}} = P / C_{\\text{eff}}` 的等权 MSE
   （``objective="regression"``），避免将可变的业务考核分母硬编码进训练目标。
2. **折内历史段恒定容量标签**：训练折内部使用 :func:`compute_fold_train_segment_capacity` 计算段内恒定装机，
   去除 Channel A 早期滚窗爬坡噪声，且绝不触碰 ``date > train_end`` 的未来数据。
3. **纯时序内层早停 + 全量重训**：每个外层训练折取最后 15%（至少 14 个完整自然日）作内层验证确定 ``best_iteration``，
   再以 ``1.15 * best_iteration`` 在 100% 外层训练折上重训，兼顾无泄漏与最近季节样本利用率。
4. **严格因果验证还原**：外层验证折统一通过四步物理后处理（Channel A 因果装机 + 限电削顶 + 夜间强制归零）还原为 kW。
"""

from __future__ import annotations

import inspect
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from .capacity import compute_fold_train_segment_capacity
from .evaluation import (
    FoldSpec,
    evaluate_predictions,
    postprocess_power,
)

# 检查当前 LightGBM 版本是否支持新版 eval_X / eval_y（4.7+ 弃用 eval_set，同时向下兼容 Colab 旧版本）
_LGB_SUPPORTS_EVAL_XY = "eval_X" in inspect.signature(lgb.LGBMRegressor.fit).parameters

# 默认 LightGBM 稳健超参（注：macOS ARM 上单模型 n_jobs=1 比多线程竞争快约 3 倍）
DEFAULT_LGB_PARAMS: dict[str, Any] = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 60,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": 1,
    "verbose": -1,
}


def make_temporal_inner_split(
    dates: pd.Series,
    val_ratio: float = 0.15,
    min_val_days: int = 14,
) -> tuple[np.ndarray, np.ndarray]:
    """按完整日历日将训练折切分为严格时序的 ``(inner_train_mask, inner_val_mask)``。

    保证内层验证集的所有日期严格晚于内层训练集，且同一天不会同时出现在两边。
    """
    uniq_days = np.sort(pd.to_datetime(dates).unique())
    n_val = max(min_val_days, int(round(len(uniq_days) * val_ratio)))
    # 防止样本较少时内层验证占比超过 1/3
    n_val = min(n_val, max(1, len(uniq_days) // 3))
    cutoff = uniq_days[-n_val]
    d_arr = pd.to_datetime(dates).to_numpy()
    val_mask = d_arr >= cutoff
    tr_mask = ~val_mask
    return tr_mask, val_mask


def fit_predict_lgb_with_retrain(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    dates_tr: pd.Series,
    X_va: pd.DataFrame,
    params: dict[str, Any] | None = None,
    max_estimators: int = 2000,
    early_stopping_rounds: int = 50,
    retrain_scale: float = 1.15,
) -> tuple[np.ndarray, lgb.LGBMRegressor, int]:
    """使用“时序内层早停 -> 1.15× 树数全量重训”两阶段流程拟合 LightGBM 并输出验证集预测。

    Returns
    -------
    tuple[np.ndarray, lgb.LGBMRegressor, int]
        ``(预测数组, 全量重训后的模型对象, 最终树棵数)``。
    """
    p = {**DEFAULT_LGB_PARAMS, **(params or {})}
    # 单台逆变器早期小样本折（< 5000 行）自动放宽叶子最小样本数，避免欠拟合
    if len(X_tr) < 5000 and "min_child_samples" not in (params or {}):
        p["min_child_samples"] = 30

    in_tr_m, in_va_m = make_temporal_inner_split(dates_tr)
    if in_tr_m.sum() >= 100 and in_va_m.sum() >= 30:
        probe = lgb.LGBMRegressor(n_estimators=max_estimators, **p)
        callbacks = [lgb.early_stopping(early_stopping_rounds, verbose=False)]
        if _LGB_SUPPORTS_EVAL_XY:
            # LightGBM >= 4.7 新版无告警接口
            probe.fit(
                X_tr.iloc[in_tr_m],
                y_tr[in_tr_m],
                eval_X=X_tr.iloc[in_va_m],
                eval_y=y_tr[in_va_m],
                callbacks=callbacks,
            )
        else:
            # 向下兼容旧版 LightGBM（如部分 Colab 运行环境）
            probe.fit(
                X_tr.iloc[in_tr_m],
                y_tr[in_tr_m],
                eval_set=[(X_tr.iloc[in_va_m], y_tr[in_va_m])],
                callbacks=callbacks,
            )
        best_iter = int(getattr(probe, "best_iteration_", 300) or 300)
        # 样本量增加约 1/(1-0.15) ≈ 1.18 倍，按 1.15 倍温和放大树棵数
        final_iters = int(np.clip(round(best_iter * retrain_scale), 50, max_estimators))
    else:
        final_iters = 300

    model = lgb.LGBMRegressor(n_estimators=final_iters, **p)
    model.fit(X_tr, y_tr)
    preds = model.predict(X_va)
    return preds, model, final_iters


def _prepare_fold_train_target(
    tr_df: pd.DataFrame,
    daily_cap_df: pd.DataFrame | None,
    train_end: pd.Timestamp,
) -> pd.DataFrame:
    """在训练折内部计算干净的标准化功率标签 ``_y_train = active_power_kw / C_eff_segment``。

    当传入 ``daily_cap_df`` 时，调用 :func:`compute_fold_train_segment_capacity` 仅用 ``<= train_end`` 数据
    计算各拓扑段内恒定容量，消除折初装机爬坡噪声，且绝不泄露未来验证折信息。
    """
    out = tr_df.copy()
    if daily_cap_df is not None:
        seg_cap = compute_fold_train_segment_capacity(daily_cap_df, train_end)
        out = out.merge(seg_cap, on=["station_id", "date"], how="left")
        denom = out["c_eff_train_segment_kw"].fillna(out["c_eff_channel_a_kw"]).to_numpy(dtype="float64")
        y = out["active_power_kw"].to_numpy(dtype="float64") / np.maximum(denom, 1.0)
    else:
        y = out["power_norm"].to_numpy(dtype="float64")
    out["_y_train"] = y
    # 剔除极端非物理异常标签（超出 [0, 1.8]）
    out = out[np.isfinite(out["_y_train"]) & (out["_y_train"] >= 0.0) & (out["_y_train"] <= 1.8)].copy()
    return out


def _group_assignments(arch: str) -> dict[str, str]:
    """返回不同建模架构（``M1 / M2a / M2b / M3``）的逆变器分组映射字典。

    - ``M1``：7 台逆变器各自独立建模（7 个模型）；
    - ``M2a``：按楼顶 vs 停车场分 2 组建模；
    - ``M2b``：按机型与区域细分 4 组建模（楼顶120kW / 楼顶150kW / 停车场南 / 停车场北）；
    - ``M3``：全厂 7 台共享 1 个全局统一模型（通过 ``station_id / area_group / inverter_model`` 区分个体特征）。
    """
    if arch == "M3":
        return {}  # 全部逆变器归入统一分组 "ALL"
    if arch == "M2a":
        return {
            "楼顶-1号光伏": "rooftop",
            "楼顶-2号光伏": "rooftop",
            "楼顶-3号光伏": "rooftop",
            "停车场南-1号光伏": "parking",
            "停车场南-2号光伏": "parking",
            "停车场南-3号光伏": "parking",
            "停车场北-5号光伏": "parking",
        }
    if arch == "M2b":
        return {
            "楼顶-1号光伏": "rooftop_120kw",
            "楼顶-2号光伏": "rooftop_150kw",
            "楼顶-3号光伏": "rooftop_150kw",
            "停车场南-1号光伏": "parking_south",
            "停车场南-2号光伏": "parking_south",
            "停车场南-3号光伏": "parking_south",
            "停车场北-5号光伏": "parking_north",
        }
    if arch == "M1":
        return {}  # 按单台 station_id 逐一训练
    raise ValueError(f"不支持的模型架构 arch: {arch!r}，可选 M1 / M2a / M2b / M3")


def _align_categoricals(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """统一训练集与验证集类别列的 ``CategoricalDtype`` 类别字典。

    避免 pandas 在 ``merge`` 或字符串读取后将 ``category`` 退化为 ``object/str`` 导致 LightGBM 报错，
    或因两表类别顺序不一致引发类别编码错位。
    """
    x_tr = tr_df[cols].copy()
    x_va = va_df[cols].copy()
    for c in cols:
        if (
            x_tr[c].dtype == "object"
            or str(x_tr[c].dtype) in ("string", "str")
            or isinstance(x_tr[c].dtype, pd.CategoricalDtype)
        ):
            cats = sorted(set(x_tr[c].dropna().astype(str)).union(set(x_va[c].dropna().astype(str))))
            cat_type = pd.CategoricalDtype(categories=cats)
            x_tr[c] = x_tr[c].astype(str).astype(cat_type)
            x_va[c] = x_va[c].astype(str).astype(cat_type)
    return x_tr, x_va


def run_24h_cv(
    train_df_full: pd.DataFrame,
    val_df_full: pd.DataFrame,
    feature_cols: list[str],
    folds: list[FoldSpec],
    arch: str = "M3",
    daily_cap_df: pd.DataFrame | None = None,
    lgb_params: dict[str, Any] | None = None,
    denominator_mode: str = "rated_kw",
    daytime_elevation_deg: float = 0.0,
    upper_ratio: float = 1.15,
    return_models: bool = False,
) -> dict[str, Any]:
    """执行 24h 模型的时间扩展窗口交叉验证（支持 M1/M2a/M2b/M3 及跨天气源训练/验证）。

    支持 ``train_df_full`` 与 ``val_df_full`` 指向不同天气数据源（例如阶段 06 的 ``T1 Day-0 训练 -> Day-1 验证``
    或 ``T3 混合训练 -> Day-1 验证`` 策略对比实验）。
    """
    gmap = _group_assignments(arch)
    # 单站独立模型 M1 下，station_id / area_group / inverter_model 为常量列，自动剔除
    use_cols = [c for c in feature_cols if not (arch == "M1" and c in ("station_id", "area_group", "inverter_model"))]

    oof_list: list[pd.DataFrame] = []
    fold_metrics: list[dict[str, Any]] = []
    fitted_models: dict[tuple[str, str], lgb.LGBMRegressor] = {}
    iter_counts: list[int] = []

    for f in folds:
        # 训练集仅取干净白天样本（is_valid_train & ~is_night），防止夜间 0 点和限电/故障样本污染拟合
        tr_raw = train_df_full[
            (train_df_full["date"] <= f.train_end)
            & train_df_full["is_valid_train"]
            & (~train_df_full["is_night"])
        ]
        tr = _prepare_fold_train_target(tr_raw, daily_cap_df, f.train_end)

        # 验证集取完整净评估样本（含白天与夜间，包含限电正常发电日，仅排除故障与缺测）
        va = val_df_full[
            (val_df_full["date"] >= f.val_start)
            & (val_df_full["date"] <= f.val_end)
            & val_df_full["is_valid_eval_net"]
        ].copy()

        # 仅对验证集白天行调用树模型，夜间行通过后处理严格归零
        day_va_mask = ~va["is_night"].to_numpy(dtype=bool)
        y_norm_pred = np.zeros(len(va), dtype="float64")

        if arch == "M3":
            groups_va = {"ALL": np.where(day_va_mask)[0]}
            groups_tr = {"ALL": tr}
        elif arch == "M1":
            groups_va = {
                st: np.where(day_va_mask & (va["station_id"].to_numpy() == st))[0]
                for st in sorted(va["station_id"].unique())
            }
            groups_tr = {st: tr[tr["station_id"] == st] for st in groups_va}
        else:
            va_grp = va["station_id"].map(gmap).to_numpy()
            tr_grp = tr["station_id"].map(gmap)
            uniq_g = sorted(set(gmap.values()))
            groups_va = {g: np.where(day_va_mask & (va_grp == g))[0] for g in uniq_g}
            groups_tr = {g: tr[tr_grp == g] for g in uniq_g}

        for gname, va_pos in groups_va.items():
            if len(va_pos) == 0:
                continue
            tr_g = groups_tr[gname]
            if len(tr_g) < 50:
                # 冷启动保护：若单站/分组在早期折中样本不足 50 条，自动回退借用全厂样本池
                tr_g = tr
            x_tr_g, x_va_g = _align_categoricals(tr_g, va.iloc[va_pos], use_cols)
            preds_g, mdl_g, n_it = fit_predict_lgb_with_retrain(
                x_tr_g,
                tr_g["_y_train"].to_numpy(dtype="float64"),
                tr_g["date"],
                x_va_g,
                params=lgb_params,
            )
            y_norm_pred[va_pos] = preds_g
            iter_counts.append(n_it)
            if return_models:
                fitted_models[(f.name, gname)] = mdl_g

        va["y_norm_pred"] = y_norm_pred.astype("float32")
        va["pred_kw"] = postprocess_power(
            y_norm_pred,
            va["c_eff_channel_a_kw"],
            va["p_clip_channel_a_kw"],
            va["rated_kw"],
            va["solar_elevation"],
            daytime_elevation_deg=daytime_elevation_deg,
            upper_ratio=upper_ratio,
        ).astype("float32")
        va["fold"] = f.name

        _, summ = evaluate_predictions(
            va,
            pred_col="pred_kw",
            denominator_mode=denominator_mode,
            daytime_elevation_deg=daytime_elevation_deg,
        )
        assert summ["min_night_zero_pct"] == 100.0, f"验证折 {f.name} 出现夜间非零预测！"
        fold_metrics.append({"fold": f.name, "arch": arch, **summ})
        oof_list.append(va)

    oof_df = pd.concat(oof_list, ignore_index=True)
    fold_df = pd.DataFrame(fold_metrics)
    per_station, overall_summ = evaluate_predictions(
        oof_df,
        pred_col="pred_kw",
        denominator_mode=denominator_mode,
        daytime_elevation_deg=daytime_elevation_deg,
    )
    return {
        "oof_df": oof_df,
        "fold_df": fold_df,
        "per_station": per_station,
        "overall_oof_summary": overall_summ,
        "fold_mean_summary": {
            "acc_day_6f": float(fold_df["equal_acc_day_pct"].mean()),
            "acc_full_6f": float(fold_df["equal_acc_full_pct"].mean()),
            "acc_day_w_6f": float(fold_df["weighted_acc_day_pct"].mean()),
            "acc_day_eff_6f": float(fold_df["equal_acc_day_eff_pct"].mean()),
            "site_acc_day_6f": float(fold_df["site_acc_day_pct"].mean()),
            "site_acc_full_6f": float(fold_df["site_acc_full_pct"].mean()),
            "mae_day_kw": float(fold_df["mean_mae_day_kw"].mean()),
            "mean_iters": float(np.mean(iter_counts)),
        },
        "models": fitted_models,
    }


def run_monthly_blocked_cv_m3(
    df_full: pd.DataFrame,
    feature_cols: list[str],
    blocked_folds: list[dict[str, Any]],
    lgb_params: dict[str, Any] | None = None,
    denominator_mode: str = "rated_kw",
    daytime_elevation_deg: float = 0.0,
    upper_ratio: float = 1.15,
) -> dict[str, Any]:
    """在 M3 全局模型上运行“按月留一阻塞交叉验证（±3 天隔离带）”，用于特征筛选稳态双保险。

    由于主 6 折扩展窗口早期历史样本偏短，部分跨季节特征（如 ``day_of_year``）在 13 个月全周期
    留一验证下能得到更稳定的边际贡献估计。
    """
    oof_list = []
    fold_rows = []
    p = {**DEFAULT_LGB_PARAMS, **(lgb_params or {})}

    for bf in blocked_folds:
        tr = df_full[
            ((df_full["date"] < bf["embargo_start"]) | (df_full["date"] > bf["embargo_end"]))
            & df_full["is_valid_train"]
            & (~df_full["is_night"])
        ]
        va = df_full[
            (df_full["date"] >= bf["val_start"])
            & (df_full["date"] <= bf["val_end"])
            & df_full["is_valid_eval_net"]
        ].copy()
        if len(va) == 0 or len(tr) < 500:
            continue

        # 固定树数（250 棵 @ lr=0.05），保证各特征候选集在相同容量下快速、公平对比
        x_tr_b, x_va_b = _align_categoricals(tr, va, feature_cols)
        p_blk = {**p, "learning_rate": 0.05}
        mdl = lgb.LGBMRegressor(n_estimators=250, **p_blk)
        mdl.fit(x_tr_b, tr["power_norm"].to_numpy(dtype="float64"))

        day_m = ~va["is_night"].to_numpy(dtype=bool)
        yn = np.zeros(len(va), dtype="float64")
        if day_m.any():
            yn[day_m] = mdl.predict(x_va_b.loc[day_m])
        va["pred_kw"] = postprocess_power(
            yn,
            va["c_eff_channel_a_kw"],
            va["p_clip_channel_a_kw"],
            va["rated_kw"],
            va["solar_elevation"],
            daytime_elevation_deg=daytime_elevation_deg,
            upper_ratio=upper_ratio,
        ).astype("float32")
        _, summ = evaluate_predictions(va, "pred_kw", denominator_mode=denominator_mode, daytime_elevation_deg=daytime_elevation_deg)
        fold_rows.append({"fold": bf["name"], **summ})
        oof_list.append(va)

    fold_df = pd.DataFrame(fold_rows)
    oof_df = pd.concat(oof_list, ignore_index=True)
    return {
        "oof_df": oof_df,
        "fold_df": fold_df,
        "acc_day_mean": float(fold_df["equal_acc_day_pct"].mean()),
        "acc_full_mean": float(fold_df["equal_acc_full_pct"].mean()),
    }


def compute_oof_permutation_importance(
    oof_df: pd.DataFrame,
    models: dict[tuple[str, str], lgb.LGBMRegressor],
    feature_cols: list[str],
    denominator_mode: str = "rated_kw",
    daytime_elevation_deg: float = 0.0,
    upper_ratio: float = 1.15,
    n_repeats: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    """计算 M3 全局模型的向量化 OOF 置换重要性（Permutation Importance）。

    原理：在每个外层验证折上随机打乱单个特征列（重复 ``n_repeats`` 次），重新走完模型推理与四步物理后处理，
    统计“7 台等权白天准确率下降幅度（单位：百分点 pp）”。
    - 数值 > 0（且多数折为正）：说明打乱该特征会损害验证集精度，为正向有效特征；
    - 数值 <= 0：说明该特征在样本外无贡献甚至带来过拟合噪声，是特征剪枝的重点候选。
    """
    from .evaluation import resolve_denominator

    rng = np.random.default_rng(seed)
    # 预先缓存每个验证折的原始数组与基准准确率（避免在循环中重复分组/拷贝）
    fold_cache = {}
    for fold_name, grp in oof_df.groupby("fold", sort=False):
        day_g = grp[~grp["is_night"]].reset_index(drop=True)
        X_base = day_g[feature_cols].copy()
        cat_info = {}
        for c in feature_cols:
            if (
                X_base[c].dtype == "object"
                or str(X_base[c].dtype) in ("string", "str")
                or isinstance(X_base[c].dtype, pd.CategoricalDtype)
            ):
                dt = pd.CategoricalDtype(categories=sorted(oof_df[c].dropna().astype(str).unique()))
                X_base[c] = X_base[c].astype(str).astype(dt)
                cat_info[c] = dt
        st_slices = []
        for _, sg in day_g.groupby("station_id", sort=True):
            st_slices.append((sg.index.to_numpy(), resolve_denominator(sg, denominator_mode)))

        y_true = day_g["active_power_kw"].to_numpy(dtype="float64")
        c_eff = day_g["c_eff_channel_a_kw"].to_numpy(dtype="float64")
        p_clip = day_g["p_clip_channel_a_kw"].to_numpy(dtype="float64")
        rated = day_g["rated_kw"].to_numpy(dtype="float64")
        elev = day_g["solar_elevation"].to_numpy(dtype="float64")

        err0 = day_g["pred_kw"].to_numpy(dtype="float64") - y_true
        base_acc = float(np.mean([(1.0 - np.sqrt(np.mean(err0[idx] ** 2)) / dn) * 100.0 for idx, dn in st_slices]))
        fold_cache[fold_name] = (X_base, cat_info, y_true, st_slices, c_eff, p_clip, rated, elev, base_acc)

    rows = []
    for col in feature_cols:
        fold_drops = []
        for fold_name, (X_base, cat_info, y_true, st_slices, c_eff, p_clip, rated, elev, base_acc) in fold_cache.items():
            mdl = models[(fold_name, "ALL")]
            X_perm = X_base.copy()
            orig_vals = X_base[col].to_numpy().copy()
            dt = cat_info.get(col)
            rep_drops = []
            for _ in range(n_repeats):
                pv = rng.permutation(orig_vals)
                X_perm[col] = pd.Categorical(pv, dtype=dt) if dt is not None else pv
                yn = mdl.predict(X_perm)
                p_kw = postprocess_power(yn, c_eff, p_clip, rated, elev, daytime_elevation_deg, upper_ratio)
                err = p_kw - y_true
                perm_acc = float(np.mean([(1.0 - np.sqrt(np.mean(err[idx] ** 2)) / dn) * 100.0 for idx, dn in st_slices]))
                rep_drops.append(base_acc - perm_acc)
            fold_drops.append(float(np.mean(rep_drops)))
        rows.append(
            {
                "feature": col,
                "perm_drop_day_pp": float(np.mean(fold_drops)),
                "perm_drop_std_pp": float(np.std(fold_drops)),
                "n_pos_folds": int(sum(d > 0.0 for d in fold_drops)),
                "n_neg_folds": int(sum(d < 0.0 for d in fold_drops)),
            }
        )
    return pd.DataFrame(rows).sort_values("perm_drop_day_pp", ascending=False).reset_index(drop=True)
