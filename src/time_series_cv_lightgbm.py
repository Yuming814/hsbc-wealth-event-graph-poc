# src/time_series_cv_lightgbm.py
import os
import json
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from lightgbm import early_stopping
from sklearn.metrics import roc_auc_score, average_precision_score

warnings.filterwarnings("ignore")

# ===================== 配置区 =====================
DATA_PATH = "data/curated/customer_panel_with_label.csv"
DATE_COL = "date"
CUSTOMER_ID = "customer_id"

REAL_LABEL = "real_inquiry_label"
RULE_LABEL = "rule_inquiry_label"
LABEL_COL = REAL_LABEL

TRAIN_WINDOW_DAYS = 180
VALID_WINDOW_DAYS = 30
STEP_DAYS = 30
EMBARGO_TRADING_DAYS = 10
MAX_SCALE_POS_WEIGHT = 50  # 防止极端不平衡导致权重爆炸

BASE_FEATURES = [
    "ret_5d_weighted", "net_ret_5d_weighted", "vol_10d_weighted",
    "drawdown_20d", "total_exposure", "net_exposure", "n_assets_held",
    "has_short_position", "treasury_10y", "treasury_2y",
    "yield_curve_10y2y", "vix", "usd_broad_index"
]
KG_FEATURES = [
    "market_has_kg_event_today", "customer_has_direct_kg_event", "customer_kg_event_count"
]
ALL_FEATURES = BASE_FEATURES + KG_FEATURES

EXCLUDE_PATH = "data/curated/label_feature_exclude.json"
OUTPUT_DIR = "output"

LGB_PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "verbosity": -1,
    "random_state": 42,
}
# ==================================================


def load_exclude_fields():
    if os.path.exists(EXCLUDE_PATH):
        with open(EXCLUDE_PATH, "r", encoding="utf-8") as f:
            return json.load(f).get("rule_label_determinants", [])
    return ["drawdown_20d", "vol_10d_weighted"]


def prepare_features(feature_list, label_col):
    feats = list(feature_list)
    if label_col.startswith("rule_"):
        exclude = load_exclude_fields()
        dropped = [f for f in feats if f in exclude]
        feats = [f for f in feats if f not in exclude]
        if dropped:
            print(f"[INFO] 规则标签实验，剔除标签判定字段：{dropped}")
    return feats


def rolling_windows(all_dates, train_window_days, valid_window_days, step_days, embargo_trading_days):
    """优化：基于实际数据日期列表进行滚动，避免自然日与交易日错位"""
    all_dates = np.sort(all_dates)
    # 找到初始训练集结束的索引
    start_date = pd.Timestamp(all_dates[0])
    current_train_end = start_date + pd.Timedelta(days=train_window_days)
    
    while current_train_end <= pd.Timestamp(all_dates[-1]):
        train_start = current_train_end - pd.Timedelta(days=train_window_days)
        
        # 隔离期（寻找大于等于 current_train_end 的日期索引）
        after_train_idx = np.searchsorted(all_dates, current_train_end.to_datetime64())
        if after_train_idx + embargo_trading_days >= len(all_dates):
            break
            
        valid_start_idx = after_train_idx + embargo_trading_days
        valid_start = pd.Timestamp(all_dates[valid_start_idx])
        valid_end = valid_start + pd.Timedelta(days=valid_window_days)

        yield train_start, current_train_end, valid_start, valid_end
        
        # 步进：按自然日步进，寻找下一个窗口
        current_train_end += pd.Timedelta(days=step_days)


def threshold_sweep(y_true, y_score, thresholds=None):
    if thresholds is None:
        thresholds = np.arange(0.10, 0.91, 0.05)
    rows = []
    for t in thresholds:
        y_pred = (y_score >= t).astype(int)
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        rows.append({"threshold": round(float(t), 2), "precision": precision, "recall": recall, "f1": f1})
    return pd.DataFrame(rows)


def no_skill_f1_from_pos_rate(pos_rate: float) -> float:
    if pos_rate is None or pos_rate <= 0:
        return 0.0
    return 2 * pos_rate / (1 + pos_rate)


def daily_score_dispersion(valid_df: pd.DataFrame, y_pred: np.ndarray) -> dict:
    eval_df = pd.DataFrame({DATE_COL: valid_df[DATE_COL].values, "y_pred": y_pred})
    daily = eval_df.groupby(DATE_COL)["y_pred"].agg(["std", "mean", "count"])
    daily_multi = daily[daily["count"] >= 2]

    within_std_mean = float(daily_multi["std"].mean()) if len(daily_multi) else np.nan
    between_std = float(daily["mean"].std()) if len(daily) > 1 else np.nan
    overall_std = float(eval_df["y_pred"].std())
    
    if overall_std and overall_std > 0 and not np.isnan(within_std_mean):
        within_ratio = within_std_mean / overall_std
    else:
        within_ratio = np.nan

    return {
        "within_std_mean": within_std_mean,
        "between_std": between_std,
        "overall_std": overall_std,
        "within_ratio": within_ratio,
        "n_valid_dates": int(len(daily_multi)),
    }


def calc_top_k_metrics(valid_df: pd.DataFrame, y_pred: np.ndarray, k_list=[10, 50]) -> dict:
    """[新增] 计算每天预测分数 Top-K 的命中率和召回率（业务落地指标）"""
    eval_df = pd.DataFrame({
        DATE_COL: valid_df[DATE_COL].values,
        "y_true": valid_df[LABEL_COL].values,
        "y_pred": y_pred
    })
    
    metrics = {}
    for k in k_list:
        # 按日期分组，提取预测概率最高的 K 个客户
        top_k_df = eval_df.groupby(DATE_COL, group_keys=False).apply(
            lambda x: x.nlargest(k, "y_pred")
        )
        
        # 计算全局的 Precision@K 和 Recall@K
        total_tp = top_k_df["y_true"].sum()
        total_predicted = len(top_k_df)
        total_actual_pos = eval_df["y_true"].sum()
        
        precision_k = total_tp / total_predicted if total_predicted > 0 else 0
        recall_k = total_tp / total_actual_pos if total_actual_pos > 0 else 0
        
        metrics[f"precision_at_{k}"] = precision_k
        metrics[f"recall_at_{k}"] = recall_k
        
    return metrics


def run_experiment(df, feature_list, label_col, experiment_name):
    missing = [f for f in feature_list if f not in df.columns]
    if missing:
        print(f"[WARN] {experiment_name} 特征缺失，跳过：{missing}")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    work = df[df[label_col] >= 0].copy()
    work[DATE_COL] = pd.to_datetime(work[DATE_COL])
    work = work.sort_values(DATE_COL).reset_index(drop=True)
    all_dates = work[DATE_COL].unique()

    results, threshold_frames, importance_records = [], [], []

    for train_start, train_end, valid_start, valid_end in rolling_windows(
        all_dates, TRAIN_WINDOW_DAYS, VALID_WINDOW_DAYS, STEP_DAYS, EMBARGO_TRADING_DAYS
    ):
        train_df = work[(work[DATE_COL] >= train_start) & (work[DATE_COL] < train_end)]
        valid_df = work[(work[DATE_COL] >= valid_start) & (work[DATE_COL] < valid_end)]

        train_df = train_df.dropna(subset=[label_col])
        valid_df = valid_df.dropna(subset=[label_col])

        if len(train_df) < 100 or len(valid_df) < 20:
            continue
        if train_df[label_col].nunique() < 2 or valid_df[label_col].nunique() < 2:
            continue

        # ==============================================================
        # 【重要修复】修复早停泄露：从 train_df 尾部切出 20% 作为早停集
        # ==============================================================
        unique_train_dates = np.sort(train_df[DATE_COL].unique())
        if len(unique_train_dates) < 10:
            continue # 训练期太短，无法切分早停集
            
        es_split_idx = int(len(unique_train_dates) * 0.8)
        es_cutoff_date = unique_train_dates[es_split_idx]
        
        es_train = train_df[train_df[DATE_COL] < es_cutoff_date]
        es_valid = train_df[train_df[DATE_COL] >= es_cutoff_date]

        # 确保早停集中正负样本都有
        if es_train[label_col].nunique() < 2 or es_valid[label_col].nunique() < 2:
            continue

        X_es_train, y_es_train = es_train[feature_list], es_train[label_col]
        X_es_valid, y_es_valid = es_valid[feature_list], es_valid[label_col]
        
        X_valid, y_valid = valid_df[feature_list], valid_df[label_col]

        # 限制 scale_pos_weight，防止权重爆炸
        pos = int(y_es_train.sum())
        neg = len(y_es_train) - pos
        raw_weight = neg / pos if pos > 0 else 1.0
        scale_pos_weight = min(raw_weight, MAX_SCALE_POS_WEIGHT)

        params = LGB_PARAMS.copy()
        params["scale_pos_weight"] = scale_pos_weight

        # 使用独立的 es_train 和 es_valid 训练与早停
        train_data = lgb.Dataset(X_es_train, label=y_es_train)
        es_valid_data = lgb.Dataset(X_es_valid, label=y_es_valid, reference=train_data)

        model = lgb.train(
            params,
            train_set=train_data,
            valid_sets=[es_valid_data],
            num_boost_round=500,
            callbacks=[early_stopping(stopping_rounds=30, verbose=False)],
        )
        
        # 在完全隔离的 valid_df 上做最终的推理与评估
        y_pred = model.predict(X_valid, num_iteration=model.best_iteration)

        roc_auc = roc_auc_score(y_valid, y_pred)
        pr_auc = average_precision_score(y_valid, y_pred)

        th_df = threshold_sweep(y_valid.values, y_pred)
        best_row = th_df.loc[th_df["f1"].idxmax()] if len(th_df) else None

        valid_pos_rate = float(y_valid.mean())
        no_skill_f1 = no_skill_f1_from_pos_rate(valid_pos_rate)
        dispersion = daily_score_dispersion(valid_df, y_pred)
        
        # 计算新增的 Top-K 业务指标
        top_k_metrics = calc_top_k_metrics(valid_df, y_pred, k_list=[10, 50])

        res_dict = {
            "experiment": experiment_name,
            "train_start": str(train_start.date()),
            "train_end": str(train_end.date()),
            "valid_start": str(valid_start.date()),
            "valid_end": str(valid_end.date()),
            "train_size": len(train_df),
            "valid_size": len(valid_df),
            "train_pos_rate": float(train_df[label_col].mean()),
            "valid_pos_rate": valid_pos_rate,
            "scale_pos_weight": round(scale_pos_weight, 4),
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "best_threshold": float(best_row["threshold"]) if best_row is not None else np.nan,
            "best_precision": float(best_row["precision"]) if best_row is not None else np.nan,
            "best_recall": float(best_row["recall"]) if best_row is not None else np.nan,
            "best_f1": float(best_row["f1"]) if best_row is not None else np.nan,
            "no_skill_f1": no_skill_f1,
            "f1_gain_vs_no_skill": (float(best_row["f1"]) - no_skill_f1) if best_row is not None else np.nan,
            "within_std_mean": dispersion["within_std_mean"],
            "between_std": dispersion["between_std"],
            "overall_std": dispersion["overall_std"],
            "within_ratio": dispersion["within_ratio"],
            "n_valid_dates": dispersion["n_valid_dates"],
        }
        # 将 Top-K 指标并入结果字典
        res_dict.update(top_k_metrics)
        results.append(res_dict)

        th_df["experiment"] = experiment_name
        th_df["valid_start"] = str(valid_start.date())
        th_df["valid_end"] = str(valid_end.date())
        threshold_frames.append(th_df)

        for feat, gain in zip(feature_list, model.feature_importance(importance_type="gain")):
            importance_records.append({
                "experiment": experiment_name,
                "valid_start": str(valid_start.date()),
                "feature": feat,
                "gain": float(gain),
            })

    res_df = pd.DataFrame(results)
    th_all = pd.concat(threshold_frames, ignore_index=True) if threshold_frames else pd.DataFrame()
    imp_df = pd.DataFrame(importance_records)
    return res_df, th_all, imp_df


def summarize(name, res_df):
    if res_df.empty:
        print(f"{name}: 无有效轮次")
        return
    print(f"\n{name}: 轮次={len(res_df)}")
    print(f"  平均 ROC-AUC        = {res_df['roc_auc'].mean():.4f}")
    print(f"  平均 PR-AUC         = {res_df['pr_auc'].mean():.4f}")
    print(f"  平均 valid 正样本率 = {res_df['valid_pos_rate'].mean():.4f}")
    print(f"  平均 best_threshold = {res_df['best_threshold'].mean():.4f}")
    print(f"  平均 best_precision = {res_df['best_precision'].mean():.4f}")
    print(f"  平均 best_recall    = {res_df['best_recall'].mean():.4f}")
    print(f"  平均 best_F1        = {res_df['best_f1'].mean():.4f}")
    print(f"  平均 no_skill_F1    = {res_df['no_skill_f1'].mean():.4f}")
    print(f"  平均 F1 增益(vs no_skill) = {res_df['f1_gain_vs_no_skill'].mean():+.4f}")
    
    # [新增] Top-K 业务指标汇报
    print(f"  平均 Precision@10   = {res_df['precision_at_10'].mean():.4f} (前10个里真出险的比例)")
    print(f"  平均 Recall@10      = {res_df['recall_at_10'].mean():.4f}")
    print(f"  平均 Precision@50   = {res_df['precision_at_50'].mean():.4f} (前50个里真出险的比例)")
    print(f"  平均 Recall@50      = {res_df['recall_at_50'].mean():.4f}")

    print(f"  train_size min/mean/max = {res_df['train_size'].min()}/{res_df['train_size'].mean():.0f}/{res_df['train_size'].max()}")
    print(f"  同日期内分数 std 均值(within_std_mean) = {res_df['within_std_mean'].mean():.6f}")
    print(f"  within_ratio(组内/整体)                = {res_df['within_ratio'].mean():.4f} （越接近 0 越像日期分类器）")


def top_importance(imp_df, experiment, k=10):
    sub = imp_df[imp_df["experiment"] == experiment]
    if sub.empty:
        return
    avg = sub.groupby("feature")["gain"].mean().sort_values(ascending=False).head(k)
    print(f"\n{experiment} Top{k} 特征重要性（gain 均值）：")
    print(avg.to_string())


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = pd.read_csv(DATA_PATH, parse_dates=[DATE_COL])
    print(f"数据总行数：{len(df)}")
    print(f"主实验标签：{LABEL_COL}")

    rule_feats = prepare_features(BASE_FEATURES, RULE_LABEL)
    rule_res, rule_th, rule_imp = run_experiment(df, rule_feats, RULE_LABEL, "rule_baseline")

    real_base_feats = prepare_features(BASE_FEATURES, REAL_LABEL)
    base_res, base_th, base_imp = run_experiment(df, real_base_feats, REAL_LABEL, "real_baseline")

    real_all_feats = prepare_features(ALL_FEATURES, REAL_LABEL)
    kg_res, kg_th, kg_imp = run_experiment(df, real_all_feats, REAL_LABEL, "real_with_kg")

    summarize("实验0 规则标签基线（剔除判定字段）", rule_res)
    summarize("实验1 真实标签 + 基线（无 KG）", base_res)
    summarize("实验2 真实标签 + 基线 + KG", kg_res)

    if not base_res.empty and not kg_res.empty:
        print(f"\nKG 增量：ROC-AUC {kg_res['roc_auc'].mean() - base_res['roc_auc'].mean():+.4f}，"
              f"PR-AUC {kg_res['pr_auc'].mean() - base_res['pr_auc'].mean():+.4f}，"
              f"Precision@50 {kg_res['precision_at_50'].mean() - base_res['precision_at_50'].mean():+.4f}")

    top_importance(base_imp, "real_baseline")
    top_importance(kg_imp, "real_with_kg")

    all_res = pd.concat([rule_res, base_res, kg_res], ignore_index=True)
    all_th = pd.concat([rule_th, base_th, kg_th], ignore_index=True) if any(not x.empty for x in [rule_th, base_th, kg_th]) else pd.DataFrame()
    all_imp = pd.concat([rule_imp, base_imp, kg_imp], ignore_index=True) if any(not x.empty for x in [rule_imp, base_imp, kg_imp]) else pd.DataFrame()

    all_res.to_csv(os.path.join(OUTPUT_DIR, "stage2_cv_results.csv"), index=False)
    all_th.to_csv(os.path.join(OUTPUT_DIR, "stage2_threshold_sweep.csv"), index=False)
    all_imp.to_csv(os.path.join(OUTPUT_DIR, "stage2_feature_importance.csv"), index=False)
    print(f"\n✅ 结果保存至 {OUTPUT_DIR}/")