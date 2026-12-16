# src/03_05_batch_explain_high_risk.py
import pandas as pd
import shap
import joblib
import pickle
import numpy as np
import os

# 【修复】统一使用项目根目录的绝对路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "output", "df_data.parquet")
MODEL_PATH = os.path.join(PROJECT_ROOT, "output", "model_kg.pkl")
META_PATH = os.path.join(PROJECT_ROOT, "output", "meta_info.pkl")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "output", "batch_high_risk_explanation.csv")

df = pd.read_parquet(DATA_PATH)
model = joblib.load(MODEL_PATH)
with open(META_PATH, "rb") as f:
    meta = pickle.load(f)
feat_kg = meta["feat_kg"]

explainer = shap.TreeExplainer(model)
X_df = df[feat_kg]
X_np = X_df.values.astype(np.float64)

prob = model.predict_proba(X_df)[:, 1]

threshold = 0.7
mask = prob > threshold
high_risk_df = df[mask].copy()
high_risk_X_np = X_np[mask]

if len(high_risk_df) == 0:
    print(f"✅ 当前数据中没有预测概率 > {threshold} 的高风险样本，无需生成批量解释。")
    # 为了避免后续脚本报错，仍然生成一个空表带表头
    pd.DataFrame(columns=["customer_id", "date", "feature", "shap_value"]).to_csv(OUTPUT_PATH, index=False)
    exit(0)

print(f"正在解释 {len(high_risk_df)} 条高风险样本...")
shap_vals = explainer.shap_values(high_risk_X_np)
if isinstance(shap_vals, list):
    shap_vals = shap_vals[1]

batch_rows = []
for idx, row in enumerate(high_risk_df.itertuples()):
    sv = shap_vals[idx]
    for f_name, s in zip(feat_kg, sv):
        batch_rows.append({
            "customer_id": row.customer_id,
            "date": row.date,
            "feature": f_name,
            "shap_value": s
        })

batch_all = pd.DataFrame(batch_rows)
batch_all.to_csv(OUTPUT_PATH, index=False)
print(f"✅ 批量解释完成，共 {len(high_risk_df)} 条预警记录，文件：{OUTPUT_PATH}")