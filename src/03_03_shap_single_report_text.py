# src/03_03_plot_dashboard.py
import os
import pickle
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch

# ===================== 路径配置 =====================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(PROJECT_ROOT, "output", "cache")
REPORT_DIR = os.path.join(PROJECT_ROOT, "output", "reports")
os.makedirs(REPORT_DIR, exist_ok=True)

# ===================== 字体与样式配置 =====================
PREFERRED_FONTS = ["SimHei", "Microsoft YaHei", "PingFang SC", "Arial Unicode MS"]
for font_name in PREFERRED_FONTS:
    if font_name in [f.name for f in fm.fontManager.ttflist]:
        plt.rcParams["font.sans-serif"] = [font_name]
        break
plt.rcParams["axes.unicode_minus"] = False

COLOR_BG = "#F4F6F8"       
COLOR_CARD = "#FFFFFF"     
COLOR_TEXT_MAIN = "#333333"
COLOR_TEXT_LIGHT = "#7F8C8D"
COLOR_RISK_HIGH = "#E74C3C" 
COLOR_RISK_LOW = "#3498DB"  
COLOR_ACTION = "#F39C12"    


def load_cache(customer_id, date_str):
    cache_path = os.path.join(CACHE_DIR, f"shap_cache_{customer_id}_{date_str}.pkl")
    with open(cache_path, "rb") as f:
        return pickle.load(f)


def format_value(name, val):
    """将特征原始数值转换为业务易读的字符串"""
    if pd.isna(val): return "缺失"
    if name in ("has_short_position", "market_has_kg_event_today", "customer_has_direct_kg_event"):
        return "是" if int(val) == 1 else "否"
    if name in ("n_assets_held", "customer_kg_event_count"):
        return f"{int(val)}"
    if name in ("drawdown_20d", "vol_10d_weighted", "ret_5d_weighted", "net_ret_5d_weighted"):
        return f"{val:.2%}"
    if name in ("total_exposure", "net_exposure"):
        return f"{val:,.0f}"  # 大额金额不要小数，带千分位
    if name in ("treasury_10y", "treasury_2y", "yield_curve_10y2y"):
        return f"{val:.2f}"
    if name in ("vix", "usd_broad_index"):
        return f"{val:.2f}"
    return f"{val:.4f}"


def draw_card(ax, x, y, w, h):
    """画圆角背景卡片"""
    card = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        ec="none", fc=COLOR_CARD, alpha=1.0
    )
    ax.add_patch(card)


def main(customer_id=65, date_str="2023-06-01"):
    cache = load_cache(customer_id, date_str)
    csv_path = os.path.join(REPORT_DIR, f"single_alert_{customer_id}_{date_str}_explain.csv")
        
    df = pd.read_csv(csv_path)
    
    # 提取信息
    prob = cache.get("sample_prob", 0.0)
    base_prob = 1.0 / (1.0 + np.exp(-cache["base_value"]))
    threshold_flag = cache.get("threshold_flag", "UNKNOWN")
    
    # 状态文本中文化
    display_flag = "高风险预警" if threshold_flag == "HIGH_RISK" else "安全 (低于阈值)"
    flag_color = COLOR_RISK_HIGH if threshold_flag == "HIGH_RISK" else COLOR_RISK_LOW
    
    # 拆解正向和负向
    pos_df = df[df["shap_value"] > 0].sort_values("shap_value", ascending=False).head(3)
    neg_df = df[df["shap_value"] < 0].sort_values("shap_value", ascending=True).head(3)
    
    # ===================== 绘图 =====================
    fig, ax = plt.subplots(figsize=(12, 8), facecolor=COLOR_BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    
    # 1. 顶部标题区
    ax.text(0.05, 0.95, "客户持仓风险预警 - 归因解释报告", fontsize=20, fontweight="bold", color=COLOR_TEXT_MAIN)
    ax.text(0.05, 0.91, f"客户: {customer_id}  |  日期: {date_str}", fontsize=11, color=COLOR_TEXT_LIGHT)
    
    # 2. 核心指标卡片 (KPI)
    draw_card(ax, 0.05, 0.70, 0.90, 0.17)
    ax.text(0.15, 0.79, f"{prob:.2%}", fontsize=32, fontweight="bold", color=flag_color)
    ax.text(0.15, 0.73, "模型预测概率", fontsize=11, color=COLOR_TEXT_LIGHT)
    
    ax.text(0.45, 0.79, f"{base_prob:.2%}", fontsize=26, fontweight="bold", color=COLOR_TEXT_MAIN)
    ax.text(0.45, 0.73, "基准平均概率", fontsize=11, color=COLOR_TEXT_LIGHT)
    
    ax.text(0.75, 0.78, display_flag, fontsize=18, fontweight="bold", color=flag_color)
    ax.text(0.75, 0.73, "风险判定", fontsize=11, color=COLOR_TEXT_LIGHT)
    
    # 3. 风险因子卡片 (左右分栏)
    # --- 左侧：推高因子 ---
    draw_card(ax, 0.05, 0.25, 0.43, 0.40)
    ax.text(0.08, 0.59, "▲ 风险推高主要因子", fontsize=14, fontweight="bold", color=COLOR_RISK_HIGH)
    
    y_pos = 0.51
    for i, (_, row) in enumerate(pos_df.iterrows()):
        val_str = format_value(row["feature"], row["feature_value"])
        ax.text(0.08, y_pos, f"{i+1}. {row['feature_cn']}", fontsize=12, fontweight="bold", color=COLOR_TEXT_MAIN)
        ax.text(0.10, y_pos - 0.04, f"当前值: {val_str}", fontsize=10, color=COLOR_TEXT_LIGHT)
        ax.text(0.32, y_pos - 0.04, f"贡献: {row['prob_delta']:+.1%}", fontsize=10, color=COLOR_RISK_HIGH, fontweight="bold")
        y_pos -= 0.10

    # --- 右侧：抑制因子 ---
    draw_card(ax, 0.52, 0.25, 0.43, 0.40)
    ax.text(0.55, 0.59, "▼ 风险抑制主要因子", fontsize=14, fontweight="bold", color=COLOR_RISK_LOW)
    
    y_pos = 0.51
    for i, (_, row) in enumerate(neg_df.iterrows()):
        val_str = format_value(row["feature"], row["feature_value"])
        ax.text(0.55, y_pos, f"{i+1}. {row['feature_cn']}", fontsize=12, fontweight="bold", color=COLOR_TEXT_MAIN)
        ax.text(0.57, y_pos - 0.04, f"当前值: {val_str}", fontsize=10, color=COLOR_TEXT_LIGHT)
        ax.text(0.79, y_pos - 0.04, f"贡献: {row['prob_delta']:+.1%}", fontsize=10, color=COLOR_RISK_LOW, fontweight="bold")
        y_pos -= 0.10

    # 4. 业务建议卡片
    draw_card(ax, 0.05, 0.05, 0.90, 0.15)
    if threshold_flag == "HIGH_RISK" or prob >= 0.5:
        action_text = "建议立即回访"
        detail_text = "排查大额减仓与空头方向风险；确认客户持仓意图及后续操作计划"
    else:
        action_text = "常规监控"
        detail_text = "无需专项动作，纳入常规风险监控"
        
    ax.text(0.08, 0.15, f"【业务建议】 {action_text}", fontsize=14, fontweight="bold", color=COLOR_ACTION)
    ax.text(0.08, 0.09, f"说明: {detail_text}", fontsize=11, color=COLOR_TEXT_MAIN)
    
    # 5. 底部水印
    ax.text(0.95, 0.02, "Generated by HSBC Wealth AI POC", fontsize=8, color=COLOR_TEXT_LIGHT, ha="right")

    out_path = os.path.join(REPORT_DIR, f"alert_dashboard_{customer_id}_{date_str}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"✅ 业务看板图已保存至: {out_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--customer_id", type=int, default=65)
    parser.add_argument("--date", type=str, default="2023-06-01")
    args = parser.parse_args()
    main(args.customer_id, args.date)