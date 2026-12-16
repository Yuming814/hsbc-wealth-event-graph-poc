# src/03_02_shap_single_plot_force.py
import os
import pickle
import textwrap
import datetime
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 无界面环境
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import shap

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ===================== 路径配置 =====================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(PROJECT_ROOT, "output", "cache")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output", "plots")

os.makedirs(OUTPUT_DIR, exist_ok=True)

MIN_PNG_BYTES = 15 * 1024  # 瀑布图内容较多，阈值提升至 15KB 防止空白

# ===================== 字体与样式配置 =====================
PREFERRED_FONTS = ["SimHei", "Microsoft YaHei", "PingFang SC", "Arial Unicode MS"]
FONT_FOUND = False

for font_name in PREFERRED_FONTS:
    if font_name in [f.name for f in fm.fontManager.ttflist]:
        plt.rcParams["font.sans-serif"] = [font_name]
        FONT_FOUND = True
        break
        
if not FONT_FOUND:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    logger.warning("[WARN] 系统中未找到中文字体，图表中的中文将显示为方块！建议安装 SimHei。")
    
plt.rcParams["axes.unicode_minus"] = False


def load_cache(customer_id: int, date_str: str) -> dict:
    cache_path = os.path.join(CACHE_DIR, f"shap_cache_{customer_id}_{date_str}.pkl")
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"缓存文件不存在: {cache_path}")
    with open(cache_path, "rb") as f:
        return pickle.load(f)


def validate_inputs(cache: dict):
    shap_v = cache["shap_v"]
    if hasattr(shap_v, "values"):
        shap_v = shap_v.values
    if isinstance(shap_v, list):
        shap_v = shap_v[1] if len(shap_v) == 2 else shap_v[0]
    shap_v = np.asarray(shap_v, dtype=float)
    if shap_v.ndim == 3:
        shap_v = shap_v[:, :, 1]
    if shap_v.ndim == 1:
        shap_v = shap_v.reshape(1, -1)
    if shap_v.ndim != 2 or shap_v.shape[0] != 1:
        raise ValueError(f"shap_v 形状异常：{shap_v.shape}，期望 (1, n_features)")

    feature_names = list(cache["feature_names"])
    sample = cache["sample"]
    if shap_v.shape[1] != len(feature_names):
        raise ValueError(f"shap_v 列数 {shap_v.shape[1]} != feature_names 长度 {len(feature_names)}")

    ev = cache["base_value"]
    if hasattr(ev, "values"):
        ev = ev.values
    ev_arr = np.asarray(ev).ravel()
    if ev_arr.size == 1:
        base_value = float(ev_arr[0])
    elif ev_arr.size == 2:
        base_value = float(ev_arr[1])
    else:
        raise ValueError(f"base_value 形状异常：{ev_arr.shape}")

    return shap_v, base_value, feature_names


def build_title_text(cache: dict) -> tuple[str, str, str]:
    """组装标题、副标题、页脚说明"""
    sample_row = cache["sample_row"]
    cid = sample_row.get("customer_id")
    date = str(sample_row.get("date"))[:10]
    sample_prob = cache.get("sample_prob", 0.0)
    sample_label = cache.get("sample_label")
    label_col = cache.get("sample_label_col", "")
    threshold_flag = cache.get("threshold_flag", "UNKNOWN")
    
    # 计算基准概率，方便业务方理解 Log-Odds 和概率的区别
    base_value = cache.get("base_value", 0.0)
    if isinstance(base_value, (list, np.ndarray)):
        base_value = base_value[0] if len(base_value) == 1 else base_value[1]
    base_prob = 1.0 / (1.0 + np.exp(-base_value))

    title = "客户持仓风险预警 - SHAP 局部归因瀑布图"
    
    parts = [
        f"客户ID: {cid}", 
        f"日期: {date}", 
        f"基准概率: {base_prob:.2%}",
        f"预测概率: {sample_prob:.2%}", 
        f"判定: {threshold_flag}"
    ]
    if sample_label is not None and not (isinstance(sample_label, float) and np.isnan(sample_label)):
        parts.append(f"真实标签({label_col}): {int(sample_label)}")
    subtitle = " | ".join(parts)

    selection = cache.get("sample_selection", {})
    footer_note = f"样本溯源：通过 customer_id={selection.get('customer_id')} 且 date={selection.get('date')} 精确锁定。"
    
    return title, subtitle, footer_note


def build_business_warning(cache: dict) -> str:
    """组装业务警告，并使用 textwrap 换行"""
    meta = cache.get("meta", {})
    model_label = str(meta.get("model_label", "unknown"))
    warnings = []

    if model_label.startswith("rule_"):
        warnings.append("当前模型由规则标签训练，SHAP 解释的是规则复现，不等同于真实业务风险。")

    if "customer_has_direct_kg_event" in cache.get("feature_names", []):
        sample_row = cache.get("sample_row")
        try:
            kg_val = int(sample_row.get("customer_has_direct_kg_event", 0) or 0)
        except Exception:
            kg_val = 0
        if kg_val == 0:
            warnings.append("该样本客户级 KG 未命中事件，图谱解释仅反映市场级日期标志。")

    if not warnings:
        return ""
    
    # 合并并折行，防止过长；将 Emoji 替换为纯文本防乱码
    combined = "【解释局限性说明】\n" + " ".join(f"[警告] {w}" for w in warnings)
    return textwrap.fill(combined, width=100)


def format_feature_value(name, val):
    """将特征原始数值转换为业务易读的字符串"""
    if pd.isna(val): return "缺失"
    if name in ("has_short_position", "market_has_kg_event_today", "customer_has_direct_kg_event"):
        return "是" if int(val) == 1 else "否"
    if name in ("n_assets_held", "customer_kg_event_count"):
        return f"{int(val)}"
    if name == "drawdown_20d":
        return f"{val:.2%}"
    if name == "vol_10d_weighted":
        return f"{val:.2%}"
    # 针对超大金额加上千分位，防止 1e11 这种长数字糊在一起
    if name in ("total_exposure", "net_exposure"):
        return f"{val:,.2f}"
    if name in ("treasury_10y", "treasury_2y", "yield_curve_10y2y"):
        return f"{val:.4f}"
    if name in ("vix", "usd_broad_index"):
        return f"{val:.2f}"
    if name in ("ret_5d_weighted", "net_ret_5d_weighted"):
        return f"{val:.4%}"
    
    return f"{val:.4f}"


def main(customer_id: int = 65, date_str: str = "2023-06-01"):
    try:
        cache = load_cache(customer_id, date_str)
    except FileNotFoundError as e:
        logger.error(e)
        return

    shap_v, base_value, feature_names = validate_inputs(cache)
    feature_cn = cache.get("feature_name_cn", {})
    display_names = [feature_cn.get(f, f) for f in feature_names]
    sample = cache["sample"]

    # 预处理样本数据：转为易读的字符串格式，解决长数字和科学计数法问题
    raw_data = sample.iloc[0].values
    formatted_data = [format_feature_value(name, val) for name, val in zip(feature_names, raw_data)]

    title, subtitle, footer_note = build_title_text(cache)
    warning_text = build_business_warning(cache)

    # 构造 SHAP Explanation 对象 (支持 waterfall)
    # 注意：传入的是格式化后的字符串数据
    exp = shap.Explanation(
        values=shap_v[0],
        base_values=base_value,
        data=formatted_data,
        feature_names=display_names
    )

    # 创建画布
    plt.close("all")
    fig = plt.figure(figsize=(12, 8.5))
    
    # 绘制瀑布图 (最多展示 Top 12 特征防止过长)
    shap.plots.waterfall(exp, max_display=12, show=False)
    
    # 获取当前 Axes 进行微调
    ax = plt.gca()
    
    # 【核心修复】遍历整张图的所有文本，替换 Unicode 减号和渲染失败的方块
    for text in fig.findobj(match=matplotlib.text.Text):
        t = text.get_text()
        if '\u2212' in t or '□' in t:
            # 将方块或特殊减号替换为标准减号
            new_t = t.replace('\u2212', '-').replace('□', '-')
            text.set_text(new_t)
    
    # 添加标题与副标题
    fig.text(0.5, 0.95, title, ha="center", va="bottom", fontsize=15, fontweight="bold")
    fig.text(0.5, 0.91, subtitle, ha="center", va="bottom", fontsize=11)
    
    # 添加底部说明（图例 + 溯源 + 警告）
    legend_text = "图例：横轴为 Log-Odds 分数（并非直接概率，但方向一致）。红色条(向右)=推高风险；蓝色条(向左)=降低风险。"
    fig.text(0.5, 0.06, legend_text, ha="center", va="top", fontsize=9, color="gray")
    fig.text(0.5, 0.035, footer_note, ha="center", va="top", fontsize=9, color="gray")
    
    if warning_text:
        fig.text(0.5, 0.00, warning_text, ha="center", va="top", fontsize=9, color="darkred", 
                 bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=2))

    # 添加水印落款（合规溯源）
    meta = cache.get("meta", {})
    model_ver = meta.get("model_version", "v_unknown")
    data_ver = meta.get("data_version", "d_unknown")
    gen_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    watermark = f"Model: {model_ver} | Data: {data_ver} | Generated: {gen_time}"
    fig.text(0.95, 0.01, watermark, ha="right", va="bottom", fontsize=8, color="silver")

    # 调整布局，给底部文字留出空间
    fig.subplots_adjust(top=0.85, bottom=0.20, left=0.28, right=0.95)

    # 保存输出
    out_path = os.path.join(OUTPUT_DIR, f"shap_waterfall_{customer_id}_{date_str}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    
    # 校验文件大小
    size = os.path.getsize(out_path)
    plt.close(fig)

    if size < MIN_PNG_BYTES:
        logger.error(f"[ERROR] 生成的 PNG 疑似空白 (大小: {size} 字节)，请检查字体或渲染环境！")
        raise RuntimeError(f"PNG 渲染异常: {out_path}")
    else:
        logger.info(f"✅ 瀑布图已保存：{out_path} (大小: {size / 1024:.1f} KB)")
        if warning_text:
            print(f"\n{warning_text}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--customer_id", type=int, default=65)
    parser.add_argument("--date", type=str, default="2023-06-01")
    args = parser.parse_args()
    
    main(args.customer_id, args.date)