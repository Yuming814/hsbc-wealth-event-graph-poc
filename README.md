\# HSBC Wealth Event Graph PoC



\## 1. 项目概述



本项目是一个面向财富管理场景的 \*\*Graph-Based Event-to-Customer Risk \& Advisory PoC\*\*。目标是验证能否将宏观新闻事件、资产类别/具体资产、客户持仓风险与可解释业务动作串成一条可审计的证据链。



核心链路：



```text

新闻事件三元组

&#x20; → 谓词归一化 / 实体规范化 / 事件去重（416 个事件簇）

&#x20; → 事件实体 → 资产类别 → 具体资产（两跳映射）

&#x20; → 客户-日特征面板（262,144 行 × 20 列）

&#x20; → 规则标签 / 真实标签对照

&#x20; → LightGBM 时序滚动验证

&#x20; → SHAP 局部/全局归因 + 审计日志 + 业务建议看板

```



> 说明：项目使用 2 张公开数据 + 3 张模拟数据。PoC 目标是验证技术链路与产品形态，不将模拟数据中的统计关联直接等同于真实业务因果。



\---



\## 2. 数据集



\### 原始数据



| 文件 | 来源 | 内容 |

|---|---|---|

| `findkg\_event\_triples.csv` | 公开数据 FinDKG | 1,236 条金融事件三元组，覆盖 2018–2026 |

| `us\_macro\_daily.csv` | 公开数据 FRED | 美国宏观日频数据（10Y/2Y 国债收益率、期限利差、VIX、美元指数等） |

| `sim\_asset\_price.csv` | 模拟生成 | 4 个资产、2 个资产类别（Equity / Bond）的价格序列 |

| `daily\_holdings.csv` | 模拟生成 | 客户-日-资产持仓快照，约 104 万行 |

| `customer\_date\_label.csv` | 模拟生成 | 客户日级交易/咨询标签（0/1） |



具体资产：`TechEquity`、`ConsumeEquity`（Equity）；`ShortBond`、`LongBond`（Bond）。



\---



\## 3. 模块构建过程



\### 模块 1：数据准备与事件图构建



1\. \*\*谓词归一化\*\*

&#x20;  - 将自由文本谓词归入 13 类有限关系本体 + `OTHER`。

&#x20;  - 同时抽取边属性：`direction`、`magnitude`、`unit`、`time\_window`。

&#x20;  - 典型映射：`surged 33.2% over five trading days` → `SURGE`，`direction=+`，`magnitude=33.2`，`unit=%`，`time\_window=five trading days`。



2\. \*\*实体规范化\*\*

&#x20;  - 通过 `entity\_map.csv` 合并别名、修正跨类型残留。

&#x20;  - 数值幅度短语（如 `25 basis points over five days`）标记为 `\_\_NUMERIC\_\_`，不参与事件共享实体匹配。



3\. \*\*事件去重\*\*

&#x20;  - 约束：时间窗口 ±3 天 + 共享规范实体 + 簇内最大跨度 7 天。

&#x20;  - 并查集求连通分量。

&#x20;  - 1,236 条三元组 → \*\*416 个事件簇\*\*，平均簇大小 3.0；基准用例 `findkg\_0` 与 `findkg\_1` 正确同属 `C0001`。



4\. \*\*两跳资产映射\*\*

&#x20;  - 第一跳：`event\_entity → target\_asset\_class`（`config/event\_entity\_asset\_impact.csv`，33 条映射）。

&#x20;  - 第二跳：`asset\_class → asset\_id`（`output/asset\_class\_asset\_edges.csv`，4 条静态边）。

&#x20;  - 原因：`TechEquity` 等具体资产不在新闻三元组中，必须通过 `Equity` 类别作为中间本体连接。



\---



\### 模块 2：客户面板构建



\- 产物：`data/curated/customer\_panel.csv`

\- 粒度与规模：\*\*262,144 行 × 20 列\*\*，94 名客户，约 2,789 天。

\- 缺失率：\*\*5.06%\*\*，来自滚动窗口 warm-up 期（`ret\_5d` / `vol\_10d` / `drawdown\_20d` 等历史不足）。



20 列特征分四组：



| 分组 | 列数 | 内容 |

|---|---:|---|

| 组合收益与风险 | 6 | 5 日加权收益、净收益、10 日加权波动率、20 日回撤、最大单一资产权重、前三大权重 |

| 敞口与分散度 | 4 | 总暴露、净暴露、非零持仓资产数、是否有负持仓 |

| 宏观背景 | 5 | 10Y/2Y 收益率、10Y-2Y 利差、VIX、美元广义指数 |

| KG 特征 | 3 | 当日市场事件标志、客户持仓直接命中事件、过去 5 日命中事件数 |



\#### 构建中暴露的两个关键数据问题



1\. \*\*负持仓是系统性符号翻转\*\*

&#x20;  - 约 32 万行负持仓，占 30.8%；四个资产全部存在、客户覆盖接近全量、份额量级与正持仓相当。

&#x20;  - 通过 `hold\_value = hold\_share × price` 校验：ratio 中位数 1.0000，100% 落在 ±1% 内 → 数值正确，仅符号错误。

&#x20;  - 处理：取绝对值修正。修正后 `has\_short\_position` 全 0、`net\_exposure` 无负值。



2\. \*\*原始标签按日期统一打标\*\*

&#x20;  - `trade\_label` 正样本率 80.7%，但每天 374 个客户要么全 1、要么全 0。

&#x20;  - 客户间正样本率标准差仅 0.0018 → 市场级标签，不是客户级行为标签。



KG 特征通过“事件 → 资产类别 → 具体资产 → 客户持仓”两跳链路接入；`kg\_event\_asset\_map.csv` 共 \*\*1,480 条\*\*事件-资产映射，覆盖 407 个事件、4 个资产。



\---



\### 模块 3：标签生成与防泄露



原始真实标签不可用于客户级建模，因此构造规则代理标签：



\- `rule\_trade\_label = 1`：`drawdown\_20d` 低于当日 5% 分位 \*\*或\*\* `vol\_10d\_weighted` 高于当日 95% 分位。

\- `rule\_inquiry\_label = 1`：回撤低于当日 10% 分位 \*\*或\*\* 波动率高于当日 90% 分位。

\- 按日横截面分位数动态定阈值，正样本率控制在 5%–20%，保证客户间区分度。

\- 语义说明：规则标签是“组合风险暴露状态”的代理，不是真实客户交易行为标签。



\#### 防标签泄露



规则标签由 `drawdown\_20d` 和 `vol\_10d\_weighted` 直接定义。若建模时保留这两个字段，模型只需背下“回撤低于阈值就预测 1”即可 100% 准确。



因此输出 `label\_feature\_exclude.json`：



```json

{

&#x20; "rule\_label\_determinants": \["drawdown\_20d", "vol\_10d\_weighted"],

&#x20; "note": "使用 rule\_\*\_label 建模时，必须剔除上述特征，防止标签泄露！"

}

```



模块四读取规则标签实验时自动剔除；控制台会打印：



```text

\[INFO] 规则标签实验，剔除标签判定字段：\['vol\_10d\_weighted', 'drawdown\_20d']

```



\---



\### 模块 4：模型训练与验证



\- 模型：\*\*LightGBM\*\*（Light Gradient Boosting Machine）。

\- 选择原因：

&#x20; 1. 表格型混合特征表现优于深度学习；

&#x20; 2. 直方图算法训练快，适合多窗口时序验证；

&#x20; 3. 原生处理 5% 缺失值；

&#x20; 4. 与 SHAP TreeExplainer 高效契合。

\- 不平衡处理：`scale\_pos\_weight`，上限 `MAX\_SCALE\_POS\_WEIGHT = 50`。



\#### 时序交叉验证设计



\- 训练窗口：180 天

\- 验证窗口：30 天

\- 步长：30 天

\- 隔离期：10 个交易日

\- 早停集：从训练集尾部切出 20%，防止早停泄露



\#### 三组实验



| 实验 | 标签 | 特征 | 目的 |

|---|---|---|---|

| 实验 0 | `rule\_inquiry\_label` | 基线特征，剔除判定字段 | 检验风险状态可不可学 |

| 实验 1 | `real\_inquiry\_label` | 基线特征 | 检验真实行为标签可不可学 |

| 实验 2 | `real\_inquiry\_label` | 基线特征 + KG 特征 | 检验 KG 是否有增量 |



\#### 核心结果



| 指标 | 实验 0 | 实验 1 | 实验 2 |

|---|---:|---:|---:|

| 有效轮次 | 86 | 82 | 82 |

| 验证集正样本率 | 19.72% | 63.04% | 63.04% |

| ROC-AUC | \*\*0.6832\*\* | 0.4866 | 0.4910 |

| PR-AUC | 0.4694 | 0.6396 | 0.6399 |

| F1 增益 vs `no\_skill\_F1` | \*\*+0.1389\*\* | −0.0003 | −0.0002 |

| Precision@10 | \*\*0.6448\*\* | 0.6304 | 0.6304 |

| Recall@10 | 0.1091 | 0.1072 | 0.1072 |

| `within\_ratio` | \*\*0.4978\*\* | 0.1755 | 0.1787 |



解读：



\- \*\*实验 0\*\*：模型在区分客户，Precision@10 是随机基线（19.72%）的 3.3 倍。

\- \*\*实验 1\*\*：F1 增益约 0，Precision@10 恰好等于正样本率 63.04%，`within\_ratio` 仅 0.1755 → 模型主要在猜日期，是日期分类器。

\- \*\*实验 2\*\*：KG 增量 ROC-AUC 仅 +0.0045、PR-AUC +0.0002、Precision@50 +0.0000 → 无独立贡献。

\- \*\*特征重要性\*\*：前 5 名全为宏观特征（`usd\_broad\_index`、`treasury\_10y`、`vix` 等）；KG 特征 gain 约 447，前 5 宏观特征合计约 36,800，KG 仅占 1.2%。

\- 复现诊断中，客户级 KG 覆盖率实际为 0%，因此实验 2 的阴性结果需谨慎归因：KG 链路当前未有效接通。



\#### 与 RP 核心问题的对应



| RP 问题 | 当前 PoC 结论 |

|---|---|

| 行为影响 | 真实行为标签不支持客户级可预测性；规则风险状态可学 |

| 客群敏感性 | 方法上可行（实验 0 `within\_ratio` 0.4978），但受真实标签粒度限制 |

| 客户意图 | 需要咨询内容、RM 交互记录，当前二值风险状态不包含意图 |

| 业务可行动性 | 规则标签下 Precision@10 = 0.6448；真实标签下退化至随机 |



\---



\### 模块 5：SHAP 归因解释



流水线：



```text

03\_01 计算 SHAP + 七道前置校验 + 审计落盘

&#x20; → 03\_02 单样本瀑布图

&#x20; → 03\_03 自然语言归因报告 / 业务看板

&#x20; → 03\_04 全局蜂群图

&#x20; → 03\_05 批量解释高风险样本

```



\#### 客户 65 / 2023-06-01 示例



\- 基准平均概率：57.70%

\- 模型预测概率：50.65%

\- 阈值判定：`BELOW\_THRESHOLD`（安全）

\- Top 推高风险因子：美元广义指数、20 日回撤、10 日加权波动率

\- Top 抑制风险因子：总暴露、2 年期美债收益率、5 日加权收益



图表与报告均显式标注局限性：



```text

\[警告] 该样本客户级 KG 未命中事件，图谱解释仅反映市场级日期标志。

```



\#### 全局蜂群图



\- 宏观特征（美元指数、2 年期美债收益率）占绝对主导；

\- KG 特征 SHAP 值几乎全部聚集在 0 附近，印证客户级 KG 覆盖率为 0。



> \*\*重要边界\*\*：SHAP 解释的是“模型为什么给这个客户打这个分”，不是“客户为什么真的存在风险”。当前真实标签模型是日期分类器，因此 SHAP 解释的也是模型如何利用日期代理特征。模块五证明了可解释性产品链路可交付；真实业务洞察需等真实客户级标签。



\---



\## 4. 代码框架



```text

hsbc\_project/

├── config/

│   ├── entity\_map.csv                     # 实体别名规范化映射（96 条）

│   ├── event\_entity\_asset\_impact.csv      # 事件实体 → 资产类别映射（33 条）

│   └── label\_feature\_exclude.json         # 规则标签防泄露字段清单

├── data/

│   ├── raw/                               # 原始五张表

│   └── curated/

│       ├── customer\_panel.csv

│       ├── customer\_panel\_with\_label.csv

│       ├── asset\_features.csv

│       ├── kg\_event\_asset\_map.csv

│       ├── kg\_market\_features.csv

│       ├── kg\_customer\_features.csv

│       └── customer\_panel\_missing\_report.csv

├── output/

│   ├── event\_edges\_normalized.csv

│   ├── event\_edges\_canonical.csv

│   ├── event\_edges\_deduped.csv

│   ├── event\_edges\_final.csv

│   ├── event\_clusters.csv

│   ├── event\_entity\_asset\_edges.csv

│   ├── asset\_class\_asset\_edges.csv

│   ├── df\_data.parquet

│   ├── model\_kg.pkl

│   ├── meta\_info.pkl

│   ├── stage2\_cv\_results.csv

│   ├── stage2\_threshold\_sweep.csv

│   ├── stage2\_feature\_importance.csv

│   ├── batch\_high\_risk\_explanation.csv

│   ├── stage4\_\*.csv/json

│   ├── cache/

│   ├── logs/audit/

│   ├── plots/

│   └── reports/

├── src/

│   ├── data\_check.py                      # 数据质量校验与预处理

│   ├── build\_dataset.py                   # 客户面板与KG特征构建

│   ├── generate\_label.py                  # 规则标签生成与防泄露

│   ├── export\_model\_and\_meta.py           # 导出模型与meta

│   ├── time\_series\_cv\_lightgbm.py         # 时序CV与三组实验

│   ├── 03\_01\_shap\_single\_explain\_prepare.py

│   ├── 03\_02\_shap\_single\_plot\_force.py

│   ├── 03\_03\_shap\_single\_report\_text.py

│   ├── 03\_03\_plot\_dashboard.py

│   ├── 03\_04\_shap\_beeswarm\_global\_ref.py

│   ├── 03\_05\_batch\_explain\_high\_risk.py

│   ├── 04\_01\_kg\_shap\_stat.py

│   ├── 04\_02\_kg\_event\_traceback.py

│   ├── 04\_03\_model\_perf\_compare.py

│   └── 04\_04\_plot\_kg\_shap\_dist.py

└── requirements.txt

```



\---



\## 5. 复现流程



\### 环境准备



```powershell

python -m venv venv

.\\venv\\Scripts\\activate

pip install -r requirements.txt

```



关键版本锁定（避免 NumPy 2.x 与 C 扩展不兼容）：



```txt

numpy==1.26.4

pandas==2.2.3

pyarrow==18.0.0

scipy==1.14.1

scikit-learn==1.6.1

lightgbm==4.6.0

joblib==1.4.2

shap==0.46.0

numba==0.58.1

llvmlite==0.41.1

matplotlib==3.9.2

Pillow==10.4.0

kiwisolver==1.4.5

```



\### 运行顺序



```powershell

\# 模块 1：事件图构建

python build\_entity\_map.py

python run\_normalize.py

python normalize\_entities.py

python dedupe\_events.py

python unify\_types.py

python build\_asset\_impact\_map.py

python apply\_asset\_mapping.py



\# 模块 2：客户面板

python src/build\_dataset.py



\# 模块 3：标签生成

python src/generate\_label.py



\# 模块 4：时序验证与模型

python src/time\_series\_cv\_lightgbm.py

python src/export\_model\_and\_meta.py



\# 模块 5：SHAP 解释

python src/03\_01\_shap\_single\_explain\_prepare.py

python src/03\_02\_shap\_single\_plot\_force.py

python src/03\_03\_shap\_single\_report\_text.py

python src/03\_03\_plot\_dashboard.py

python src/03\_04\_shap\_beeswarm\_global\_ref.py

python src/03\_05\_batch\_explain\_high\_risk.py



\# 可选：模块 6 KG 专项验证

python src/04\_01\_kg\_shap\_stat.py

python src/04\_02\_kg\_event\_traceback.py

python src/04\_03\_model\_perf\_compare.py

python src/04\_04\_plot\_kg\_shap\_dist.py

```



> 注：若部分脚本使用相对路径 `../df\_data.parquet`，建议统一改为基于 `PROJECT\_ROOT` 的绝对路径；或在项目根目录与 `output/` 下同时放置 `df\_data.parquet`。



\---



\## 6. 核心结论



1\. \*\*技术链路可行\*\*：从 1,236 条原始三元组到 416 个事件簇、两跳资产映射、262,144 行客户面板、LightGBM 时序验证、SHAP 归因看板与审计日志，全链路可复现。

2\. \*\*规则标签可学，真实标签不可学\*\*：规则标签风险状态可由其他特征独立预测（ROC-AUC 0.6832、F1 增益 +0.1389、Precision@10 0.6448）；真实标签受市场级粒度限制，模型退化为日期分类器（ROC-AUC 0.4866、F1 增益 −0.0003、`within\_ratio` 0.1755）。

3\. \*\*KG 当前无独立增量\*\*：增量 ROC-AUC +0.0045，KG 特征 gain 仅占宏观特征 1.2%；复现诊断显示客户级 KG 覆盖率为 0%，链路未有效接通。

4\. \*\*SHAP 是解释模型，不是解释客户\*\*：当前真实标签模型为日期分类器，SHAP 反映的是模型对日期代理特征的依赖；可解释性产品形态已可交付，业务洞察需真实客户级数据。

5\. \*\*真实数据上线前的前置验证\*\*：

&#x20;  - 确认真实行为标签是客户级还是市场级；

&#x20;  - 计算事件日前后交易频率 lift，确认事件—行为存在时间关联；

&#x20;  - 控制事件密度，避免 ±7 天窗口覆盖大部分时间轴；

&#x20;  - 确认产品货架层级与事件—资产映射维护责任。



\---



\## 7. 已知局限



\- 模拟数据中事件与客户行为独立生成，无法验证真实因果。

\- 时序 CV 的 10 个交易日隔离期未完全覆盖 `drawdown\_20d` 的 20 天窗口，存在细微残留泄露，严格版本建议隔离 20 个交易日。

\- 客户级 KG 特征覆盖率为 0%，实验 2 的 KG 阴性结论应解读为“链路未接通”，而非“KG 无价值”。

\- 原始真实标签为市场级按日期打标，不支持客户级排序与细分敏感性分析。

