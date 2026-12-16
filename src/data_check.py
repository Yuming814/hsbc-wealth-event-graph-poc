# src/data_check.py
# data_check.py 是整条数据流水线的"守门员",遵循了"脏数据不阻塞全局，但核心逻辑绝不容错"的原则。
#
# 【本轮改造记录】
# [改动 1] check_mapping：适配 config/event_entity_asset_impact.csv 的文件名与列名，
#          并新增 target_asset_class 与行情表 asset_class 的交叉校验。
# [改动 3] check_cross_table_consistency：新增 hold_value ≈ hold_share × price 一致性校验。
# [改动 4] check_macro：新增每个数值字段的有效起始日与空值率日志。
# [改动 5] check_mapping：entity → 多 asset_class 的告警降级为 info，措辞改为"多类别影响"。
# 第 2 项（负持仓严重程度升级为阻断）按用户要求未改动。

import pandas as pd
import numpy as np
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

RAW_PATH = "data/raw"
CONFIG_PATH = "config"


def read_csv_safe(filepath: str, required: bool = True) -> pd.DataFrame:
    """安全读取CSV，处理文件缺失和编码问题"""
    if not os.path.exists(filepath):
        if required:
            raise FileNotFoundError(f"关键数据文件缺失: {filepath}")
        else:
            logger.warning(f"文件不存在 (将降级处理): {filepath}")
            return pd.DataFrame()
    try:
        return pd.read_csv(filepath)
    except UnicodeDecodeError:
        logger.warning(f"UTF-8 解析 {filepath} 失败，尝试使用 GBK 编码重试...")
        return pd.read_csv(filepath, encoding='gbk')


def parse_dates_safe(df: pd.DataFrame, date_cols: list) -> pd.DataFrame:
    """安全转换日期，并阻断含有脏日期的记录"""
    for col in date_cols:
        df[col] = pd.to_datetime(df[col], errors='coerce')
        nat_cnt = df[col].isna().sum()
        if nat_cnt > 0:
            raise ValueError(f"{col} 列解析失败：存在 {nat_cnt} 条非法日期（如 2023-13-01）")
    return df


def check_holdings() -> pd.DataFrame:
    f = os.path.join(RAW_PATH, "daily_holdings.csv")
    df = read_csv_safe(f)

    df["customer_id"] = df["customer_id"].astype(str)
    df["asset_id"] = df["asset_id"].astype(str)

    pk_cols = ["customer_id", "date", "asset_id"]
    for c in pk_cols:
        if df[c].isna().any():
            raise ValueError(f"daily_holdings: {c} 存在空值")
    if df.duplicated(subset=pk_cols).any():
        raise ValueError("daily_holdings: 主键重复")

    if df["hold_share"].isna().any():
        raise ValueError("daily_holdings: hold_share 存在空值")
    if df["hold_value"].isna().any():
        raise ValueError("daily_holdings: hold_value 存在空值")

    neg_value_cnt = (df["hold_value"] < 0).sum()
    if neg_value_cnt > 0:
        logger.warning(f"daily_holdings 检出 {neg_value_cnt} 条 hold_value<0 的空头持仓，建模时采用绝对值计算暴露权重")
    neg_share_cnt = (df["hold_share"] < 0).sum()
    if neg_share_cnt > 0:
        logger.warning(f"daily_holdings 检出 {neg_share_cnt} 条 hold_share<0 的持仓")

    sign_share = np.sign(df["hold_share"])
    sign_value = np.sign(df["hold_value"])
    one_zero = (sign_share == 0) != (sign_value == 0)
    sign_conflict = (sign_share * sign_value) < 0

    if one_zero.sum() > 0:
        logger.warning(f"daily_holdings 检出 {one_zero.sum()} 条 hold_share/hold_value 一方为 0 的记录")
    if sign_conflict.sum() > 0:
        logger.warning(f"daily_holdings 检出 {sign_conflict.sum()} 条 hold_share 与 hold_value 符号不一致的记录；请核查衍生品乘数或数据质量")

    df = parse_dates_safe(df, ["date"])
    logger.info("[PASS] daily_holdings 校验通过")
    return df


def check_asset_price() -> pd.DataFrame:
    f = os.path.join(RAW_PATH, "sim_asset_price.csv")
    df = read_csv_safe(f)

    df["asset_id"] = df["asset_id"].astype(str)

    pk_cols = ["asset_id", "date"]
    for c in pk_cols:
        if df[c].isna().any():
            raise ValueError(f"sim_asset_price: {c} 空值")
    if df.duplicated(subset=pk_cols).any():
        raise ValueError("sim_asset_price: 主键重复")
    if (df["price"] <= 0).any():
        raise ValueError("sim_asset_price: price 存在 <=0 的异常值")

    df = parse_dates_safe(df, ["date"])
    logger.info("[PASS] sim_asset_price 校验通过")
    return df


def check_macro() -> pd.DataFrame:
    f = os.path.join(RAW_PATH, "us_macro_daily.csv")
    df = read_csv_safe(f)

    if df["date"].isna().any():
        raise ValueError("us_macro_daily: date 空值")
    if df["date"].duplicated().any():
        raise ValueError("us_macro_daily: date 主键重复")

    df = parse_dates_safe(df, ["date"])

    # [改动 4] 逐字段打印有效起始日与空值率，让结构性缺失显性化
    numeric_cols = [c for c in df.columns if c != "date"]
    logger.info("us_macro_daily 字段覆盖度：")
    for col in numeric_cols:
        non_null = df[col].notna()
        if non_null.sum() == 0:
            logger.warning(f"  {col}: 全列为空")
            continue
        first_valid = df.loc[non_null, "date"].min().date()
        last_valid = df.loc[non_null, "date"].max().date()
        null_rate = 1 - non_null.mean()
        logger.info(
            f"  {col}: 有效区间 {first_valid} ~ {last_valid}，空值率 {null_rate:.2%}"
        )

    # 持仓日期与宏观日期的重叠度提示
    # （完整重叠度校验在 check_cross_table_consistency 里做，这里只提示宏观表自身范围）
    logger.info(f"us_macro_daily 日期范围：{df['date'].min().date()} ~ {df['date'].max().date()}")
    logger.info("[PASS] us_macro_daily 校验通过")
    return df


def check_kg() -> tuple[bool, pd.DataFrame]:
    f = os.path.join(RAW_PATH, "findkg_event_triples.csv")
    df = read_csv_safe(f, required=False)

    if df.empty:
        logger.warning("[WARN] FinDKG 文件不存在，KG 关闭")
        return False, pd.DataFrame()

    required = ["findkg_id", "event_date", "subject", "predicate", "object", "source_sentence"]
    for c in required:
        if c not in df.columns:
            logger.warning(f"[WARN] FinDKG 字段缺失（{c}），KG 关闭")
            return False, pd.DataFrame()

    df["findkg_id"] = df["findkg_id"].astype(str)

    if df["findkg_id"].isna().any():
        raise ValueError("findkg_id 存在空值")
    if df["findkg_id"].duplicated().any():
        raise ValueError("findkg_id 存在重复")

    before = len(df)
    df = df.dropna(subset=["subject", "object", "predicate", "source_sentence"])
    dropped = before - len(df)
    if dropped > 0:
        logger.warning(f"[WARN] FinDKG 丢弃 {dropped} 条缺失核心字段的三元组")

    df = parse_dates_safe(df, ["event_date"])
    logger.info("[PASS] FinDKG 校验通过，KG 开启")
    return True, df


def check_mapping(valid_asset_classes: set) -> pd.DataFrame:
    """
    [改动 1] 适配 config/event_entity_asset_impact.csv 的文件名与列名。
    [改动 5] entity → 多 asset_class 从 warning 降级为 info。
    """
    f = os.path.join(CONFIG_PATH, "event_entity_asset_impact.csv")
    df = read_csv_safe(f, required=False)

    expected_cols = {"event_entity", "target_asset_class"}
    if df.empty or not expected_cols.issubset(df.columns):
        logger.warning(
            f"[WARN] event_entity_asset_impact 缺失或字段不全（期望 {expected_cols}，"
            f"实际 {list(df.columns) if not df.empty else '空表'}），实体→资产映射失效"
        )
        return pd.DataFrame(columns=["event_entity", "target_asset_class"])

    df["event_entity"] = df["event_entity"].astype(str)
    df["target_asset_class"] = df["target_asset_class"].astype(str)

    if df["event_entity"].isna().any():
        raise ValueError("event_entity_asset_impact: event_entity 存在空值")
    if df["target_asset_class"].isna().any():
        raise ValueError("event_entity_asset_impact: target_asset_class 存在空值")
    if df.duplicated(subset=["event_entity", "target_asset_class"]).any():
        raise ValueError("event_entity_asset_impact: event_entity + target_asset_class 组合重复")

    # [改动 1] target_asset_class 必须与行情表的 asset_class 对得上
    if valid_asset_classes:
        unknown = set(df["target_asset_class"]) - valid_asset_classes
        if unknown:
            raise ValueError(
                f"event_entity_asset_impact: target_asset_class 含未知类别 {unknown}，"
                f"行情表实际类别为 {valid_asset_classes}"
            )

    # 可选字段的取值域检查
    if "impact_direction" in df.columns:
        bad_dir = set(df["impact_direction"]) - {"negative", "positive", "ambiguous"}
        if bad_dir:
            logger.warning(f"[WARN] impact_direction 含非预期取值：{bad_dir}")
    if "confidence" in df.columns:
        bad_conf = set(df["confidence"]) - {"high", "medium", "low"}
        if bad_conf:
            logger.warning(f"[WARN] confidence 含非预期取值：{bad_conf}")

    # [改动 5] entity → 多 asset_class 是设计意图，降级为 info
    entity_multi = df.groupby("event_entity")["target_asset_class"].nunique()
    multi_class = entity_multi[entity_multi > 1]
    if len(multi_class) > 0:
        logger.info(
            f"[INFO] 检出 {len(multi_class)} 个 event_entity 映射到多个资产类别"
            f"（多类别影响，属设计意图，非数据膨胀）"
        )

    # 多对一是正常的（多个实体影响同一个资产类别），不需要告警
    asset_multi = df.groupby("target_asset_class")["event_entity"].nunique()
    logger.info(
        f"[INFO] 资产类别覆盖：{asset_multi.to_dict()}"
    )

    logger.info(f"[PASS] event_entity_asset_impact 校验通过（{len(df)} 条映射）")
    return df


def check_labels() -> pd.DataFrame:
    f = os.path.join(RAW_PATH, "customer_date_label.csv")
    df = read_csv_safe(f)

    df["customer_id"] = df["customer_id"].astype(str)
    df = parse_dates_safe(df, ["date"])

    pk_cols = ["customer_id", "date"]
    if df.duplicated(subset=pk_cols).any():
        raise ValueError("customer_date_label: customer_id + date 主键重复")

    for col in ["trade_label", "inquiry_label"]:
        if col in df.columns:
            pos_rate = (df[col] == 1).mean()
            if pos_rate > 0.7 or pos_rate < 0.1:
                logger.warning(f"[WARN] {col} 正样本率异常偏高/偏低 ({pos_rate:.2%})，可能存在样本极度不平衡或数据标签泄漏")

    logger.info("[PASS] customer_date_label 校验通过")
    return df


def check_cross_table_consistency(holdings: pd.DataFrame, price: pd.DataFrame, macro: pd.DataFrame):
    """跨表一致性与时间覆盖度校验"""
    logger.info("开始执行跨表对齐校验...")

    # 1. 行情资产覆盖率（连通性）
    holding_assets = set(holdings["asset_id"].unique())
    price_assets = set(price["asset_id"].unique())
    missing_assets = holding_assets - price_assets
    if missing_assets:
        logger.warning(f"[WARN] 持仓中有 {len(missing_assets)} 个 asset_id 在行情表中找不到，下游将无法计算收益率（如: {list(missing_assets)[:5]}）")

    # 2. 宏观数据日期覆盖度
    holding_dates = set(holdings["date"].dt.date.unique())
    macro_dates = set(macro["date"].dt.date.unique())
    missing_dates = holding_dates - macro_dates
    if missing_dates:
        missing_ratio = len(missing_dates) / len(holding_dates)
        logger.warning(f"[WARN] 宏观数据与持仓日对齐后缺失 {len(missing_dates)} 天 (缺失率: {missing_ratio:.2%})，请确认是否需要 ffill (前值填充)")

    # [改动 3] hold_value ≈ hold_share × price 一致性校验
    _check_hold_value_consistency(holdings, price)


def _check_hold_value_consistency(holdings: pd.DataFrame, price: pd.DataFrame):
    """
    [改动 3] 校验 hold_value 是否约等于 hold_share × price。
    只对 hold_share 与 hold_value 同号且均非零的行做比值，避免 0 值和
    符号翻转（当前数据的已知问题）干扰比值分布。
    """
    merged = holdings.merge(
        price[["date", "asset_id", "price"]],
        on=["date", "asset_id"],
        how="left",
    )
    no_price = merged["price"].isna().sum()
    if no_price > 0:
        logger.warning(f"[WARN] {no_price} 条持仓记录在行情表中无对应价格，无法校验 hold_value")

    valid = merged[
        merged["price"].notna()
        & (merged["hold_share"] != 0)
        & (merged["hold_value"] != 0)
    ].copy()
    if valid.empty:
        logger.warning("[WARN] 无可用于 hold_value 一致性校验的记录")
        return

    same_sign = (np.sign(valid["hold_share"]) * np.sign(valid["hold_value"])) > 0
    skipped_sign = (~same_sign).sum()
    valid = valid[same_sign].copy()
    if valid.empty:
        logger.warning("[WARN] 所有非零记录符号不一致，跳过 hold_value 一致性校验")
        return

    valid["implied"] = valid["hold_share"] * valid["price"]
    valid["ratio"] = valid["hold_value"] / valid["implied"]

    ratio_median = valid["ratio"].median()
    ratio_std = valid["ratio"].std()
    within_1pct = ((valid["ratio"] - 1).abs() <= 0.01).mean()
    within_5pct = ((valid["ratio"] - 1).abs() <= 0.05).mean()

    logger.info(
        f"hold_value 一致性：参与校验 {len(valid)} 条，跳过符号不一致 {skipped_sign} 条；"
        f"ratio 中位数 {ratio_median:.4f}，std {ratio_std:.4f}；"
        f"落在 ±1% 内 {within_1pct:.1%}，±5% 内 {within_5pct:.1%}"
    )
    if within_5pct < 0.95:
        logger.warning(
            "[WARN] hold_value 与 hold_share × price 偏差超过 5% 的记录占比过高，"
            "请核查行情价格口径或 hold_value 生成逻辑"
        )
    else:
        logger.info("[PASS] hold_value 与 hold_share × price 一致性校验通过")


def run_all_check() -> dict:
    logger.info("====== 开始数据质量校验 ======")

    holdings = check_holdings()
    price = check_asset_price()
    macro = check_macro()
    labels = check_labels()
    kg_enable, kg_df = check_kg()

    # [改动 1] 先拿到行情表的 asset_class 集合，供映射表交叉校验
    valid_asset_classes = set(price["asset_class"].dropna().astype(str).unique())
    mapping = check_mapping(valid_asset_classes)

    check_cross_table_consistency(holdings, price, macro)

    logger.info("====== 所有数据表校验完成 ======")
    return {
        "holdings": holdings,
        "price": price,
        "macro": macro,
        "labels": labels,
        "kg_enable": kg_enable,
        "kg_df": kg_df,
        "mapping": mapping,
        "valid_asset_classes": valid_asset_classes,
    }


if __name__ == "__main__":
    run_all_check()