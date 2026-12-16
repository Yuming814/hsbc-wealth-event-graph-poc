# src/build_dataset.py
"""
客户面板构建。

【修复记录】
- 修复 1：build_customer_features 向量化，去掉 26 万次 Python 循环。
- 修复 2：main 入口处对 holdings 做符号翻转修正（取绝对值），
          修正后 has_short_position 在当前数据下恒为 0，保留字段以备真实数据。
- 修复 3：build_kg_feature 改用模块一产物（event_edges_final + 两跳映射），
          不再依赖 data_check 返回的原始 kg_df 与列名不匹配的 mapping。
- 顺带：n_assets_held 从 nunique 改为「非零持仓资产数」，避免笛卡尔积展开下恒为 4。
"""

import os
import pandas as pd
import numpy as np
import warnings
from data_check import run_all_check

warnings.filterwarnings("ignore", category=FutureWarning)

CURATED_DIR = "data/curated"
CURATED_OUT = f"{CURATED_DIR}/customer_panel.csv"
ASSET_FEAT_OUT = f"{CURATED_DIR}/asset_features.csv"
KG_MARKET_OUT = f"{CURATED_DIR}/kg_market_features.csv"
KG_CUSTOMER_OUT = f"{CURATED_DIR}/kg_customer_features.csv"
KG_EVENT_ASSET_OUT = f"{CURATED_DIR}/kg_event_asset_map.csv"
MISSING_REPORT_OUT = f"{CURATED_DIR}/customer_panel_missing_report.csv"

# 模块一产物
EVENT_EDGES_FINAL = "output/event_edges_final.csv"
ENTITY_ASSET_IMPACT = "config/event_entity_asset_impact.csv"
ASSET_CLASS_ASSET = "output/asset_class_asset_edges.csv"

MACRO_COLS = ["treasury_10y", "treasury_2y", "yield_curve_10y2y", "vix", "usd_broad_index"]
KG_WINDOW_DAYS = 5


# ============================================================
# 修复 2：holdings 符号翻转修正
# ============================================================
def fix_holdings_sign(holdings: pd.DataFrame) -> pd.DataFrame:
    """负持仓是系统性符号翻转（ratio 完美=1），取绝对值修正。"""
    df = holdings.copy()
    n_neg_share = int((df["hold_share"] < 0).sum())
    n_neg_value = int((df["hold_value"] < 0).sum())
    if n_neg_share or n_neg_value:
        print(f"[FIX] 符号修正：hold_share 负值 {n_neg_share} 条，hold_value 负值 {n_neg_value} 条")
    df["hold_share"] = df["hold_share"].abs()
    df["hold_value"] = df["hold_value"].abs()
    df["weight"] = df["weight"].abs()
    return df


def calc_asset_features(price_df: pd.DataFrame) -> pd.DataFrame:
    df = price_df.sort_values(["asset_id", "date"]).copy()
    df["ret_5d"] = df.groupby("asset_id")["price"].pct_change(5, fill_method=None)
    df["vol_10d"] = df.groupby("asset_id")["price"].transform(
        lambda x: x.pct_change(fill_method=None).rolling(10).std() * np.sqrt(252)
    )
    df["rolling_max"] = df.groupby("asset_id")["price"].transform(
        lambda x: x.rolling(20).max()
    )
    df["drawdown_20d"] = df["price"] / df["rolling_max"] - 1
    return df[["asset_id", "date", "ret_5d", "vol_10d", "drawdown_20d"]]


# ============================================================
# 修复 1：build_customer_features 向量化
# ============================================================
def build_customer_features(holdings: pd.DataFrame, asset_feat: pd.DataFrame) -> pd.DataFrame:
    df = holdings.merge(asset_feat, on=["asset_id", "date"], how="left")
    df["abs_hold_value"] = df["hold_value"].abs()

    # 分子预处理（乘法向量化）
    df["w_ret_contrib"] = df["ret_5d"] * df["abs_hold_value"]
    df["net_ret_contrib"] = df["ret_5d"] * df["hold_value"]
    df["vol_contrib"] = df["vol_10d"] * df["abs_hold_value"]
    df["draw_contrib"] = df["drawdown_20d"] * df["abs_hold_value"]
    df["is_short_row"] = (df["hold_value"] < 0).astype(int)
    # 修复：非零持仓资产标记
    df["is_held"] = (df["abs_hold_value"] > 0).astype(int)

    # 组内 rank，用于 top3 权重
    df["abs_rank"] = df.groupby(["customer_id", "date"])["abs_hold_value"].rank(
        method="first", ascending=False
    )

    # 基础聚合
    agg = df.groupby(["customer_id", "date"], sort=False).agg(
        w_ret_num=("w_ret_contrib", "sum"),
        net_ret_num=("net_ret_contrib", "sum"),
        vol_num=("vol_contrib", "sum"),
        draw_num=("draw_contrib", "sum"),
        w_sum=("abs_hold_value", "sum"),
        net_exp=("hold_value", "sum"),
        n_held=("is_held", "sum"),          # 修复：非零持仓资产数
        max_abs=("abs_hold_value", "max"),
        has_short=("is_short_row", "max"),
    ).reset_index()

    # top3 权重：按 rank 过滤后聚合
    top3 = (
        df[df["abs_rank"] <= 3]
        .groupby(["customer_id", "date"], sort=False)["abs_hold_value"]
        .sum()
        .rename("top3_abs")
        .reset_index()
    )
    agg = agg.merge(top3, on=["customer_id", "date"], how="left")

    # 加权特征（w_sum=0 时保持 NaN）
    valid = agg["w_sum"] > 0
    out = agg[["customer_id", "date"]].copy()
    for out_col, num_col in [
        ("ret_5d_weighted", "w_ret_num"),
        ("net_ret_5d_weighted", "net_ret_num"),
        ("vol_10d_weighted", "vol_num"),
        ("drawdown_20d", "draw_num"),
        ("max_asset_weight", "max_abs"),
        ("top3_weight", "top3_abs"),
    ]:
        out[out_col] = np.nan
        out.loc[valid, out_col] = agg.loc[valid, num_col] / agg.loc[valid, "w_sum"]

    out["total_exposure"] = agg["w_sum"].values
    out["net_exposure"] = agg["net_exp"].values
    out["n_assets_held"] = agg["n_held"].values
    out["has_short_position"] = agg["has_short"].astype(int).values
    return out


def prepare_macro(macro: pd.DataFrame) -> pd.DataFrame:
    macro = macro.copy()
    if "date" not in macro.columns:
        return pd.DataFrame(columns=["date"] + MACRO_COLS)
    macro = macro.drop_duplicates(subset=["date"], keep="last").sort_values("date")
    missing = [c for c in MACRO_COLS if c not in macro.columns]
    if missing:
        print(f"[WARN] 宏观表缺少列：{missing}，已跳过")
    # 只在字段有效区间内 ffill，有效区间之前保持 NaN
    for col in MACRO_COLS:
        if col in macro.columns:
            first_valid = macro[col].first_valid_index()
            if first_valid is not None:
                macro.loc[first_valid:, col] = macro.loc[first_valid:, col].ffill()
    keep_cols = ["date"] + [c for c in MACRO_COLS if c in macro.columns]
    return macro[keep_cols]


# ============================================================
# 修复 3：KG 特征改用模块一产物
# ============================================================
def _load_event_asset_from_module1():
    """事件 → 实体 → 资产类别 → 具体资产 的两跳映射。"""
    for p in [EVENT_EDGES_FINAL, ENTITY_ASSET_IMPACT, ASSET_CLASS_ASSET]:
        if not os.path.exists(p):
            print(f"[WARN] 模块一产物缺失: {p}，KG 客户级特征降级为全 0")
            return None, None

    edges = pd.read_csv(EVENT_EDGES_FINAL, encoding="utf-8-sig")
    entity_map = pd.read_csv(ENTITY_ASSET_IMPACT, encoding="utf-8-sig")
    class_map = pd.read_csv(ASSET_CLASS_ASSET, encoding="utf-8-sig")

    need_edges = {"findkg_id", "event_date", "subject", "object", "relation_type"}
    need_entity = {"event_entity", "target_asset_class", "impact_direction", "confidence"}
    need_class = {"source", "asset_id"}
    if not need_edges.issubset(edges.columns):
        print(f"[WARN] event_edges_final 缺字段: {need_edges - set(edges.columns)}")
        return None, None
    if not need_entity.issubset(entity_map.columns):
        print(f"[WARN] event_entity_asset_impact 缺字段: {need_entity - set(entity_map.columns)}")
        return None, None
    if not need_class.issubset(class_map.columns):
        print(f"[WARN] asset_class_asset_edges 缺字段: {need_class - set(class_map.columns)}")
        return None, None

    edges["event_date"] = pd.to_datetime(edges["event_date"])
    edges["findkg_id"] = edges["findkg_id"].astype(str)
    entity_map["event_entity"] = entity_map["event_entity"].astype(str).str.strip()
    entity_map["target_asset_class"] = entity_map["target_asset_class"].astype(str).str.strip()

    map_cols = ["event_entity", "target_asset_class", "impact_direction", "confidence"]

    # 第一跳：subject 端与 object 端都查
    subj = edges[["findkg_id", "event_date", "subject", "relation_type"]].merge(
        entity_map[map_cols], left_on="subject", right_on="event_entity", how="inner"
    ).drop(columns=["event_entity"])
    obj = edges[["findkg_id", "event_date", "object", "relation_type"]].merge(
        entity_map[map_cols], left_on="object", right_on="event_entity", how="inner"
    ).drop(columns=["event_entity"])
    event_class = pd.concat([subj, obj], ignore_index=True)
    event_class = event_class.drop_duplicates(subset=["findkg_id", "target_asset_class"])

    # 第二跳：类别 → 具体资产（关键修复：asset_id 统一为字符串）
    lookup = class_map[["source", "asset_id"]].rename(
        columns={"source": "target_asset_class"}
    ).copy()
    lookup["target_asset_class"] = lookup["target_asset_class"].astype(str).str.strip()
    lookup["asset_id"] = lookup["asset_id"].astype(str).str.strip()   # ← 修复点

    event_asset = event_class.merge(lookup, on="target_asset_class", how="inner")
    event_asset = event_asset.drop_duplicates(subset=["findkg_id", "asset_id"])

    print(f"[KG] 事件-资产映射：{len(event_asset)} 条，"
          f"覆盖 {event_asset['findkg_id'].nunique()} 个事件、"
          f"{event_asset['asset_id'].nunique()} 个资产")
    return event_asset, edges


def build_kg_feature(kg_enable: bool, holdings: pd.DataFrame, window_days: int = KG_WINDOW_DAYS):
    """
    构建 KG 特征。

    【内存修复】不再对 hold_asset（105 万行）和 event_asset（约 100 条）
    直接按 asset_id merge——asset_id 只有 4 个值，会产生 3.88 亿行笛卡尔积。
    改为按 asset_id 分组，对每个事件直接做时间窗口过滤，内存峰值降到几十 MB。
    """
    empty_market = pd.DataFrame(columns=["customer_id", "date", "market_has_kg_event_today"])
    empty_customer = pd.DataFrame(columns=["customer_id", "date",
                                           "customer_has_direct_kg_event", "customer_kg_event_count"])
    if not kg_enable:
        return empty_market, empty_customer, pd.DataFrame()

    cust_dates = holdings[["customer_id", "date"]].drop_duplicates()
    event_asset, edges = _load_event_asset_from_module1()

    if event_asset is None or event_asset.empty:
        market_feat = cust_dates.copy()
        market_feat["market_has_kg_event_today"] = 0
        customer_feat = cust_dates.copy()
        customer_feat["customer_has_direct_kg_event"] = 0
        customer_feat["customer_kg_event_count"] = 0
        return market_feat, customer_feat, pd.DataFrame()

    # ---------- 市场级：当天是否有事件 ----------
    event_dates = edges[["event_date"]].drop_duplicates().rename(columns={"event_date": "date"})
    event_dates["market_has_kg_event_today"] = 1
    market_feat = cust_dates.merge(event_dates, on="date", how="left")
    market_feat["market_has_kg_event_today"] = (
        market_feat["market_has_kg_event_today"].fillna(0).astype(int)
    )

    # ---------- 客户级：按资产分组 + 逐事件窗口过滤（避免笛卡尔积） ----------
    hold_asset = holdings[["customer_id", "date", "asset_id"]].drop_duplicates().copy()
    hold_asset["date"] = pd.to_datetime(hold_asset["date"])
    hold_asset["asset_id"] = hold_asset["asset_id"].astype(str)

    parts = []
    for aid, ev_sub in event_asset.groupby("asset_id"):
        ha = hold_asset[hold_asset["asset_id"] == str(aid)][["customer_id", "date"]]
        if ha.empty:
            continue
        for _, ev in ev_sub.iterrows():
            start = ev["event_date"] - pd.Timedelta(days=window_days)
            hit = ha[(ha["date"] >= start) & (ha["date"] <= ev["event_date"])]
            if not hit.empty:
                parts.append(hit.assign(findkg_id=ev["findkg_id"]))

    if not parts:
        customer_feat = cust_dates.copy()
        customer_feat["customer_has_direct_kg_event"] = 0
        customer_feat["customer_kg_event_count"] = 0
    else:
        merged = pd.concat(parts, ignore_index=True)
        agg = merged.groupby(["customer_id", "date"], sort=False).agg(
            customer_kg_event_count=("findkg_id", "nunique")
        ).reset_index()
        agg["customer_has_direct_kg_event"] = (agg["customer_kg_event_count"] > 0).astype(int)
        customer_feat = cust_dates.merge(agg, on=["customer_id", "date"], how="left")
        customer_feat["customer_has_direct_kg_event"] = (
            customer_feat["customer_has_direct_kg_event"].fillna(0).astype(int)
        )
        customer_feat["customer_kg_event_count"] = (
            customer_feat["customer_kg_event_count"].fillna(0).astype(int)
        )

    return market_feat, customer_feat, event_asset


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "column": df.columns,
        "missing_count": df.isna().sum().values,
        "missing_rate": df.isna().mean().values,
    })


def main():
    os.makedirs(CURATED_DIR, exist_ok=True)

    data = run_all_check()
    holdings = fix_holdings_sign(data["holdings"])   # 修复 2
    price = data["price"]
    macro = data["macro"]
    kg_enable = data["kg_enable"]

    # 1. 资产特征
    asset_feat = calc_asset_features(price)
    asset_feat.to_csv(ASSET_FEAT_OUT, index=False)
    print(f"✅ 资产级特征输出：{ASSET_FEAT_OUT}（{len(asset_feat)} 行）")

    # 2. 客户基础特征（向量化）
    cust_panel = build_customer_features(holdings, asset_feat)
    print(f"✅ 客户面板基础特征：{len(cust_panel)} 行")

    # 3. 宏观特征（merge_asof 防数据穿越）
    macro_feat = prepare_macro(macro)
    if not macro_feat.empty:
        cust_panel = cust_panel.sort_values("date").reset_index(drop=True)
        cust_panel = pd.merge_asof(
            cust_panel, macro_feat, on="date", direction="backward"
        )

    # 4. KG 特征（用模块一产物）
    kg_market, kg_customer, kg_event_asset = build_kg_feature(kg_enable, holdings)
    if not kg_event_asset.empty:
        kg_event_asset.to_csv(KG_EVENT_ASSET_OUT, index=False)
        print(f"✅ KG 事件-资产映射输出：{KG_EVENT_ASSET_OUT}（{len(kg_event_asset)} 条）")
    if not kg_market.empty:
        kg_market.to_csv(KG_MARKET_OUT, index=False)
        print(f"✅ KG 市场级特征输出：{KG_MARKET_OUT}")
    if not kg_customer.empty:
        kg_customer.to_csv(KG_CUSTOMER_OUT, index=False)
        print(f"✅ KG 客户级特征输出：{KG_CUSTOMER_OUT}")

    cust_panel = cust_panel.merge(kg_market, on=["customer_id", "date"], how="left")
    cust_panel = cust_panel.merge(kg_customer, on=["customer_id", "date"], how="left")
    for col in ["market_has_kg_event_today", "customer_has_direct_kg_event", "customer_kg_event_count"]:
        if col in cust_panel.columns:
            cust_panel[col] = cust_panel[col].fillna(0).astype(int)

    # 5. 报告与面板
    miss = missing_report(cust_panel)
    miss.to_csv(MISSING_REPORT_OUT, index=False)
    print(f"✅ 缺失率报告输出：{MISSING_REPORT_OUT}")
    print(miss.to_string(index=False))

    cust_panel.to_csv(CURATED_OUT, index=False)
    print(f"✅ 客户面板输出至 {CURATED_OUT}（{len(cust_panel)} 行 × {len(cust_panel.columns)} 列）")
    print(f"KG 开关状态：{kg_enable}")


if __name__ == "__main__":
    main()