# src/03_01_shap_single_explain_prepare.py
import os
import pickle
import json
import argparse
import datetime
import logging
import numpy as np
import pandas as pd
import shap
import joblib

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ===================== 路径配置（统一项目根目录） =====================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "output/df_data.parquet")
MODEL_PATH = os.path.join(PROJECT_ROOT, "output/model_kg.pkl")
META_PATH = os.path.join(PROJECT_ROOT, "output/meta_info.pkl")
FEATURE_CN_PATH = os.path.join(PROJECT_ROOT, "config", "output/feature_name_cn.json")

# 动态缓存与日志目录
CACHE_DIR = os.path.join(PROJECT_ROOT, "output/cache")
AUDIT_LOG_DIR = os.path.join(PROJECT_ROOT, "output/logs", "audit")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(AUDIT_LOG_DIR, exist_ok=True)

# ===================== 样本选择配置 =====================
DEFAULT_CUSTOMER_ID = 65
DEFAULT_DATE = "2023-06-01"
DEFAULT_HIGH_RISK_THRESHOLD = 0.7

# 标签优先顺序
LABEL_CANDIDATES = [
    "real_inquiry_label", "real_trade_label",
    "rule_inquiry_label", "rule_trade_label",
]

# ===================== 特征中文映射 =====================
FEATURE_NAME_CN = {
    "ret_5d_weighted": "5日加权收益率",
    "net_ret_5d_weighted": "5日净加权收益率(空头反向计入)",
    "vol_10d_weighted": "10日加权年化波动率",
    "drawdown_20d": "20日窗口回撤(相对近期峰值)",
    "total_exposure": "总暴露(绝对值)",
    "net_exposure": "净暴露(多空方向)",
    "n_assets_held": "持仓资产数(去重)",
    "has_short_position": "是否持有空头",
    "treasury_10y": "美国10年期国债收益率",
    "treasury_2y": "美国2年期国债收益率",
    "yield_curve_10y2y": "10Y-2Y期限利差",
    "vix": "VIX波动率指数",
    "usd_broad_index": "美元广义指数",
    "market_has_kg_event_today": "当日市场KG事件标志",
    "customer_has_direct_kg_event": "客户持仓直接命中KG事件",
    "customer_kg_event_count": "客户5日窗口命中KG事件数",
}

def load_feature_cn_mapping():
    mapping = dict(FEATURE_NAME_CN)
    if os.path.exists(FEATURE_CN_PATH):
        try:
            with open(FEATURE_CN_PATH, "r", encoding="utf-8") as f:
                mapping.update(json.load(f))
        except Exception as e:
            logger.warning(f"读取特征中文映射失败：{e}")
    return mapping

def load_meta():
    if not os.path.exists(META_PATH):
        raise FileNotFoundError(f"meta 文件不存在：{META_PATH}")
    with open(META_PATH, "rb") as f:
        return pickle.load(f)

def check_feature_consistency(model, feat_kg):
    """校验 feat_kg 与模型训练特征完全一致，且顺序一致"""
    model_features = None
    try:
        model_features = list(model.feature_name())
    except Exception:
        if hasattr(model, "booster_"):
            try:
                model_features = list(model.booster_.feature_name())
            except Exception:
                pass

    if model_features is None:
        logger.warning("无法从模型读取训练特征名，跳过一致性校验")
        return feat_kg

    if model_features != list(feat_kg):
        missing = set(model_features) - set(feat_kg)
        extra = set(feat_kg) - set(model_features)
        raise ValueError(
            f"feat_kg 与模型训练特征不一致：模型 {len(model_features)} 个，"
            f"meta {len(feat_kg)} 个；缺失={missing}，多余={extra}"
        )
    logger.info("[PASS] feat_kg 与模型训练特征完全一致（含顺序）")
    return feat_kg

def resolve_label_column(df, meta):
    meta_label = meta.get("label_col") if isinstance(meta, dict) else None
    if meta_label and meta_label in df.columns:
        return meta_label, "meta_info"
    for col in LABEL_CANDIDATES:
        if col in df.columns:
            return col, "fallback"
    return None, "missing"

def check_leakage_risk(meta, feat_kg):
    model_label = str(meta.get("label_col", "")) if isinstance(meta, dict) else ""
    if model_label.startswith("rule_"):
        leak_fields = [f for f in feat_kg if f in ("drawdown_20d", "vol_10d_weighted")]
        if leak_fields:
            logger.warning(f"模型由规则标签训练，且特征包含标签判定字段 {leak_fields}；"
                           f"当前 SHAP 解释的是规则复现，不是真实业务风险。")
        else:
            logger.warning(f"模型由规则标签训练，SHAP 解释的是规则代理目标。")

def check_kg_coverage(df):
    cols = [c for c in ["customer_has_direct_kg_event", "customer_kg_event_count"] if c in df.columns]
    if not cols:
        logger.warning("面板中没有客户级 KG 特征，SHAP 只能解释市场级日期标志")
        return
    for c in cols:
        cov = (df[c] > 0).mean()
        logger.info(f"客户级 KG 特征 {c} 覆盖率：{cov:.4%}")
        if cov < 1e-6:
            logger.warning(f"{c} 全 0，客户级图谱未启用。")

def check_ood_risk(sample: pd.Series, feature_names: list):
    """[新增] 异常极值检查：简单的业务常识拦截"""
    warnings = []
    # 检查几个核心风控指标是否出现极端离谱的值
    if "drawdown_20d" in feature_names and sample["drawdown_20d"] < -1.0:
        warnings.append(f"drawdown_20d 为 {sample['drawdown_20d']:.2f}，跌破 -100%（严重异常）")
    if "vol_10d_weighted" in feature_names and sample["vol_10d_weighted"] > 10.0:
        warnings.append(f"vol_10d_weighted 为 {sample['vol_10d_weighted']:.2f}，波动率超过 1000%（严重异常）")
    
    for w in warnings:
        logger.warning(f"[OOD 异常检测] {w}")

def get_positive_base_value(expected_value):
    ev = expected_value
    if hasattr(ev, "values"):
        ev = ev.values
    arr = np.asarray(ev).ravel()
    if arr.size == 1:
        return float(arr[0])
    if arr.size == 2:
        return float(arr[1])
    raise ValueError(f"expected_value 形状异常：{arr.shape}")

def get_positive_shap(shap_values):
    try:
        if hasattr(shap_values, "values"):
            shap_values = shap_values.values
        if isinstance(shap_values, list):
            sv = shap_values[1]
        else:
            sv = shap_values
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        if sv.ndim == 1:
            sv = sv.reshape(1, -1)
        return sv
    except Exception as e:
        logger.error(f"SHAP 值解析失败: {e}")
        raise

def extract_top_shap_features(feature_names, shap_v, feature_cn, top_pos=5, top_neg=3):
    """[新增] 特征降维：提取推高风险/降低风险的 Top 特征，供下游直接使用"""
    df_shap = pd.DataFrame({
        "feature": feature_names,
        "feature_cn": [feature_cn.get(f, f) for f in feature_names],
        "shap_value": shap_v[0]
    })
    
    # 正向（推高风险）
    pos_df = df_shap[df_shap["shap_value"] > 0].sort_values("shap_value", ascending=False).head(top_pos)
    # 负向（降低风险）
    neg_df = df_shap[df_shap["shap_value"] < 0].sort_values("shap_value", ascending=True).head(top_neg)
    
    return pos_df.to_dict("records"), neg_df.to_dict("records")


def main():
    parser = argparse.ArgumentParser(description="单条预警 SHAP 解释准备")
    parser.add_argument("--customer_id", type=int, default=DEFAULT_CUSTOMER_ID)
    parser.add_argument("--date", type=str, default=DEFAULT_DATE)
    args = parser.parse_args()
    
    date_str = str(pd.Timestamp(args.date).date())

    df = pd.read_parquet(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    model = joblib.load(MODEL_PATH)
    meta = load_meta()

    # 动态获取阈值
    high_risk_threshold = meta.get("high_risk_threshold", DEFAULT_HIGH_RISK_THRESHOLD) if isinstance(meta, dict) else DEFAULT_HIGH_RISK_THRESHOLD
    high_risk_reason = meta.get("high_risk_threshold_reason", "业务占位默认阈值")

    feat_kg = check_feature_consistency(model, list(meta["feat_kg"]))
    feature_names = feat_kg
    feature_cn = load_feature_cn_mapping()

    label_col, label_source = resolve_label_column(df, meta)
    model_label = meta.get("label_col", "unknown") if isinstance(meta, dict) else "unknown"

    print("===== 环境与标签信息 =====")
    print(f"模型标签：{model_label}")
    print(f"面板标签列：{label_col}（来源：{label_source}）")
    check_leakage_risk(meta, feat_kg)
    check_kg_coverage(df)

    # 样本定位
    target_mask = (df["customer_id"] == args.customer_id) & (df["date"] == pd.Timestamp(args.date))
    if not target_mask.any():
        logger.error(f"指定样本不存在：customer_id={args.customer_id}, date={args.date}")
        return

    sample_idx = df.index[target_mask][0]
    sample_row = df.loc[sample_idx]
    X_all = df[feat_kg]
    prob = model.predict_proba(X_all)[:, 1]
    sample = X_all.loc[[sample_idx]]
    sample_prob = float(prob[sample_idx])

    threshold_flag = "HIGH_RISK" if sample_prob >= high_risk_threshold else "BELOW_THRESHOLD"

    print("\n===== 待解释预警样本信息 =====")
    print(f"客户ID：{sample_row['customer_id']}")
    print(f"预警日期：{sample_row['date'].date()}")
    print(f"模型预测风险概率：{sample_prob:.4f}")
    print(f"高风险阈值：{high_risk_threshold}（{high_risk_reason}）")
    print(f"阈值判定：{threshold_flag}")

    # [新增] OOD 特征极值检查
    check_ood_risk(sample_row, feature_names)

    # 真假阳性判定
    sample_label = None
    if label_col:
        sample_label = sample_row[label_col]
        if pd.isna(sample_label):
            label_status = "标签缺失"
        elif int(sample_label) == 1 and threshold_flag == "HIGH_RISK":
            label_status = "真阳性候选（模型高风险 & 标签=1）"
        elif int(sample_label) == 0 and threshold_flag == "HIGH_RISK":
            label_status = "假阳性候选（模型高风险 & 标签=0）"
        elif int(sample_label) == 1 and threshold_flag == "BELOW_THRESHOLD":
            label_status = "假阴性候选（模型低于阈值 & 标签=1）"
        else:
            label_status = "真阴性候选（模型低风险 & 标签=0）"
        print(f"标签列 {label_col} 取值：{sample_label} → {label_status}")
    else:
        print("面板无可用标签列，无法判定真阳性/假阳性")

    # SHAP 计算
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)
    shap_v = get_positive_shap(shap_values)
    base_value = get_positive_base_value(explainer.expected_value)

    if shap_v.shape[1] != len(feat_kg):
        raise ValueError(f"SHAP 形状异常：{shap_v.shape}，期望特征数 {len(feat_kg)}")

    # [新增] 特征降维提取
    top_pos_shap, top_neg_shap = extract_top_shap_features(feature_names, shap_v, feature_cn)
    
    print("\n--- Top 5 推高风险特征 (SHAP > 0) ---")
    for f in top_pos_shap:
        print(f"  {f['feature_cn']}: +{f['shap_value']:.4f}")
    print("--- Top 3 降低风险特征 (SHAP < 0) ---")
    for f in top_neg_shap:
        print(f"  {f['feature_cn']}: {f['shap_value']:.4f}")

    # 动态路径配置
    cache_path = os.path.join(CACHE_DIR, f"shap_cache_{args.customer_id}_{date_str}.pkl")
    audit_path = os.path.join(AUDIT_LOG_DIR, f"audit_shap_{args.customer_id}_{date_str}_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}.json")

    meta_out = {
        "shap_version": getattr(shap, "__version__", "unknown"),
        "model_version": meta.get("model_version", "unknown") if isinstance(meta, dict) else "unknown",
        "data_version": meta.get("data_version", "unknown") if isinstance(meta, dict) else "unknown",
        "model_label": model_label,
        "panel_label_col": label_col,
        "label_source": label_source,
        "explain_generated_at": datetime.datetime.now().isoformat()
    }

    cache = {
        "shap_v": shap_v,
        "base_value": base_value,
        "sample": sample,
        "sample_row": sample_row,
        "feature_names": feature_names,
        "feature_name_cn": feature_cn,
        "top_pos_shap": top_pos_shap,
        "top_neg_shap": top_neg_shap,
        "sample_prob": sample_prob,
        "sample_label": sample_label,
        "sample_label_col": label_col,
        "sample_selection": {
            "rule": "customer_id + date 指定",
            "customer_id": int(args.customer_id),
            "date": date_str,
        },
        "high_risk_threshold": high_risk_threshold,
        "high_risk_threshold_reason": high_risk_reason,
        "threshold_flag": threshold_flag,
        "meta": meta_out,
    }
    
    # 1. 写入缓存
    with open(cache_path, "wb") as f:
        pickle.dump(cache, f)
    logger.info(f"SHAP 结果缓存至：{cache_path}")

    # 2. 写入审计日志 (合规要求)
    audit_log = {
        "timestamp": meta_out["explain_generated_at"],
        "customer_id": args.customer_id,
        "date": date_str,
        "model_version": meta_out["model_version"],
        "sample_prob": sample_prob,
        "threshold_flag": threshold_flag,
        "sample_label": None if pd.isna(sample_label) else int(sample_label),
        "top_pos_shap": top_pos_shap,
        "top_neg_shap": top_neg_shap
    }
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit_log, f, ensure_ascii=False, indent=2)
    logger.info(f"审计日志落盘至：{audit_path}")


if __name__ == "__main__":
    main()