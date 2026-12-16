"""
导出模块五/六所需的三个文件：
- output/df_data.parquet     面板 + 标签
- output/model_kg.pkl        最后一个窗口训练的 LightGBM 模型（带 KG）
- output/meta_info.pkl       模型元信息（feat_kg、label_col、阈值等）

运行：python src/export_model_and_meta.py
"""

import os
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb
from lightgbm import LGBMClassifier, early_stopping
import joblib

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "data/curated/customer_panel_with_label.csv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

LABEL_COL = "real_inquiry_label"
DATE_COL = "date"

TRAIN_WINDOW_DAYS = 180
VALID_WINDOW_DAYS = 30
STEP_DAYS = 30
EMBARGO_TRADING_DAYS = 10
MAX_SCALE_POS_WEIGHT = 50

BASE_FEATURES = [
    "ret_5d_weighted", "net_ret_5d_weighted", "vol_10d_weighted",
    "drawdown_20d", "total_exposure", "net_exposure", "n_assets_held",
    "has_short_position", "treasury_10y", "treasury_2y",
    "yield_curve_10y2y", "vix", "usd_broad_index",
]
KG_FEATURES = [
    "market_has_kg_event_today", "customer_has_direct_kg_event", "customer_kg_event_count",
]
ALL_FEATURES = BASE_FEATURES + KG_FEATURES

LGB_PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "verbosity": -1,
    "random_state": 42,
}


def rolling_windows(all_dates, train_days, valid_days, step_days, embargo_days):
    all_dates = np.sort(all_dates)
    current_train_end = pd.Timestamp(all_dates[0]) + pd.Timedelta(days=train_days)
    while current_train_end <= pd.Timestamp(all_dates[-1]):
        train_start = current_train_end - pd.Timedelta(days=train_days)
        after_idx = np.searchsorted(all_dates, current_train_end.to_datetime64())
        if after_idx + embargo_days >= len(all_dates):
            break
        valid_start = pd.Timestamp(all_dates[after_idx + embargo_days])
        valid_end = valid_start + pd.Timedelta(days=valid_days)
        yield train_start, current_train_end, valid_start, valid_end
        current_train_end += pd.Timedelta(days=step_days)


def main():
    # ---------- 1. 生成 df_data.parquet ----------
    print("[1/2] 生成 df_data.parquet ...")
    df = pd.read_csv(DATA_PATH, parse_dates=[DATE_COL])
    print(f"  读入 {len(df)} 行 × {len(df.columns)} 列")
    df.to_parquet(os.path.join(OUTPUT_DIR, "df_data.parquet"), index=False)
    print(f"  已写出 output/df_data.parquet")

    # ---------- 2. 训练最后一个窗口的模型并保存 ----------
    print("\n[2/2] 训练最后一个窗口的模型 ...")
    work = df[df[LABEL_COL] >= 0].copy()
    work[DATE_COL] = pd.to_datetime(work[DATE_COL])
    work = work.sort_values(DATE_COL).reset_index(drop=True)
    all_dates = work[DATE_COL].unique()

    last_model = None
    last_window = None
    for train_start, train_end, valid_start, valid_end in rolling_windows(
        all_dates, TRAIN_WINDOW_DAYS, VALID_WINDOW_DAYS, STEP_DAYS, EMBARGO_TRADING_DAYS
    ):
        train_df = work[(work[DATE_COL] >= train_start) & (work[DATE_COL] < train_end)]
        valid_df = work[(work[DATE_COL] >= valid_start) & (work[DATE_COL] < valid_end)]
        train_df = train_df.dropna(subset=[LABEL_COL])
        valid_df = valid_df.dropna(subset=[LABEL_COL])
        if len(train_df) < 100 or len(valid_df) < 20:
            continue
        if train_df[LABEL_COL].nunique() < 2 or valid_df[LABEL_COL].nunique() < 2:
            continue

        unique_train_dates = np.sort(train_df[DATE_COL].unique())
        if len(unique_train_dates) < 10:
            continue
        es_cutoff = unique_train_dates[int(len(unique_train_dates) * 0.8)]
        es_train = train_df[train_df[DATE_COL] < es_cutoff]
        es_valid = train_df[train_df[DATE_COL] >= es_cutoff]
        if es_train[LABEL_COL].nunique() < 2 or es_valid[LABEL_COL].nunique() < 2:
            continue

    pos = int(es_train[LABEL_COL].sum())
    neg = len(es_train) - pos
    spw = min(neg / pos if pos > 0 else 1.0, MAX_SCALE_POS_WEIGHT)

    model = LGBMClassifier(
        objective="binary",
        metric="auc",
        learning_rate=0.05,
        num_leaves=31,
        verbosity=-1,
        random_state=42,
        scale_pos_weight=spw,
        n_estimators=500,
    )
    model.fit(
        es_train[ALL_FEATURES], es_train[LABEL_COL],
        eval_set=[(es_valid[ALL_FEATURES], es_valid[LABEL_COL])],
        callbacks=[early_stopping(stopping_rounds=30, verbose=False)],
    )
    last_model = model
    last_window = (train_start, train_end, valid_start, valid_end)
    print(f"  窗口 {train_start.date()} ~ {train_end.date()} | "
        f"best_iter={model.best_iteration_}")
    if last_model is None:
        raise RuntimeError("没有任何窗口训练成功，无法导出模型")

    # 保存模型
    model_path = os.path.join(OUTPUT_DIR, "model_kg.pkl")
    joblib.dump(last_model, model_path)
    print(f"\n  已写出 {model_path}")
    print(f"  最后窗口：{last_window[0].date()} ~ {last_window[1].date()}")

    # 保存 meta
    meta = {
        "feat_kg": ALL_FEATURES,
        "label_col": LABEL_COL,
        "model_version": "v1.0_exported",
        "data_version": "sim_2024",
        "high_risk_threshold": 0.7,
        "high_risk_threshold_reason": "业务占位默认阈值，可按 Precision@K 校准",
        "advice_high_prob": 0.5,
        "advice_medium_prob": 0.2,
        "last_window": {
            "train_start": str(last_window[0].date()),
            "train_end": str(last_window[1].date()),
            "valid_start": str(last_window[2].date()),
            "valid_end": str(last_window[3].date()),
        },
    }
    meta_path = os.path.join(OUTPUT_DIR, "meta_info.pkl")
    with open(meta_path, "wb") as f:
        pickle.dump(meta, f)
    print(f"  已写出 {meta_path}")
    print(f"  feat_kg：{len(ALL_FEATURES)} 个特征")


if __name__ == "__main__":
    main()