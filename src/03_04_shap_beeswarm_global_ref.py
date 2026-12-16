# src/03_04_shap_beeswarm_global_ref.py
import os
import pickle
import logging
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib
matplotlib.use("Agg")  # 强制无图形界面后端
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ===================== 路径配置 =====================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "output", "df_data.parquet")
MODEL_PATH = os.path.join(PROJECT_ROOT, "output", "model_kg.pkl")
META_PATH = os.path.join(PROJECT_ROOT, "output", "meta_info.pkl")

OUTPUT_PLOT_DIR = os.path.join(PROJECT_ROOT, "output", "plots")
OUTPUT_CACHE_DIR = os.path.join(PROJECT_ROOT, "output", "cache")
os.makedirs(OUTPUT_PLOT_DIR, exist_ok=True)
os.makedirs(OUTPUT_CACHE_DIR, exist_ok=True)

PLOT_PATH = os.path.join(OUTPUT_PLOT_DIR, "shap_global_summary.png")
SHAP_PARQUET_PATH = os.path.join(OUTPUT_CACHE_DIR, "global_shap_values.parquet")

SAMPLE_SIZE = 2000
RANDOM_SEED = 42

# ===================== 字体配置 =====================
PREFERRED_FONTS = ["SimHei", "Microsoft YaHei", "PingFang SC", "Arial Unicode MS"]
FONT_FOUND = False
for font_name in PREFERRED_FONTS:
    if font_name in [f.name for f in fm.fontManager.ttflist]:
        plt.rcParams["font.sans-serif"] = [font_name]
        FONT_FOUND = True
        break
if not FONT_FOUND:
    logger.warning("[WARN] 未找到中文字体，图表中文将显示为方块！建议安装 SimHei。")
plt.rcParams["axes.unicode_minus"] = False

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


def get_positive_shap(shap_values):
    """高度兼容的提取正类 SHAP 值方法"""
    if hasattr(shap_values, "values"):
        shap_values = shap_values.values
    if isinstance(shap_values, list):
        sv = shap_values[1] if len(shap_values) == 2 else shap_values[0]
    else:
        sv = shap_values
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return sv


def stratified_sample(df: pd.DataFrame, feat_cols: list, n_samples: int = 2000, seed: int = 42):
    """
    [新增] 时序分层抽样：
    如果包含 date 列，则按时间顺序等距抽样，保证覆盖各个时间段；
    否则退化为完全随机抽样。
    """
    if "date" in df.columns:
        logger.info("检测到日期列，执行按时间线等距分层抽样，避免时间分布偏差...")
        df_sorted = df.sort_values("date").reset_index(drop=True)
        total_len = len(df_sorted)
        if total_len <= n_samples:
            return df_sorted[feat_cols]
        
        step = total_len / n_samples
        indices = [int(i * step) for i in range(n_samples)]
        return df_sorted.iloc[indices][feat_cols]
    else:
        logger.info("未检测到日期列，执行完全随机抽样...")
        return df[feat_cols].sample(n=min(n_samples, len(df)), random_state=seed)


def main():
    # 1. 加载资源
    logger.info("正在加载模型、数据与元数据...")
    df = pd.read_parquet(DATA_PATH)
    model = joblib.load(MODEL_PATH)
    with open(META_PATH, "rb") as f:
        meta = pickle.load(f)
        
    feat_kg = meta["feat_kg"]
    model_ver = meta.get("model_version", "v_unknown")
    
    # 2. 异常值检测与清洗（基础防御）
    if "drawdown_20d" in df.columns:
        extreme_cnt = (df["drawdown_20d"] < -1.0).sum()
        if extreme_cnt > 0:
            logger.warning(f"[WARN] 发现 {extreme_cnt} 条极端回撤异常值 (< -100%)，这可能会严重拉伸横轴，建议在数据预处理阶段修正。")

    # 3. 抽样
    X_sub = stratified_sample(df, feat_kg, n_samples=SAMPLE_SIZE, seed=RANDOM_SEED)
    logger.info(f"抽样完成，样本量：{len(X_sub)} 条。")

    # 4. 计算 SHAP
    logger.info("正在计算全局 SHAP 值...")
    explainer = shap.TreeExplainer(model)
    shap_v_global = get_positive_shap(explainer.shap_values(X_sub))

    if np.isnan(shap_v_global).any():
        logger.warning("[WARN] SHAP 矩阵中存在 NaN 值，请检查模型或输入数据！")

    # 5. 全局 SHAP 落盘（用于后续统计）
    df_shap = pd.DataFrame(shap_v_global, columns=[f"shap_{c}" for c in feat_kg])
    df_shap.to_parquet(SHAP_PARQUET_PATH)
    logger.info(f"✅ 全局 SHAP 矩阵已落盘：{SHAP_PARQUET_PATH}")

    # 6. 绘制蜂群图
    logger.info("正在绘制全局特征分布蜂群图...")
    display_names = [FEATURE_NAME_CN.get(f, f) for f in feat_kg]
    
    plt.figure(figsize=(12, 8))
    shap.summary_plot(
        shap_v_global, 
        X_sub, 
        feature_names=display_names, 
        show=False,
        plot_size=(12, 8)
    )
    
    # 获取当前的图进行自定义排版
    fig = plt.gcf()
    
    # 标题与图例说明
    fig.text(0.5, 0.95, "模型全局特征风险贡献分布 (SHAP Beeswarm)", ha="center", fontsize=15, fontweight="bold")
    fig.text(0.5, 0.91, "【图例】横轴：SHAP值（>0 推高风险，<0 压低风险） | 颜色：特征值大小（红色高，蓝色低）", 
             ha="center", fontsize=10, color="gray")
    
    # 合规水印落盘
    watermark = f"Model: {model_ver} | Sample Size: {len(X_sub)} | Seed: {RANDOM_SEED} | Aggregated Data: {pd.Timestamp.now().strftime('%Y-%m-%d')}"
    fig.text(0.95, 0.01, watermark, ha="right", va="bottom", fontsize=8, color="silver")

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)

    logger.info(f"✅ 全局 SHAP 汇总图已保存：{PLOT_PATH}")


if __name__ == "__main__":
    main()