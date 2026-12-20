# BU add_cap90 + CMM D20：两种三腿组合

本目录保存两个研究策略及其子策略源代码：

- `BU-ADDCAP90-SPARE-D20-v1`：先保留 `add_cap90`，再让 D20 使用未占用的目标风险预算。
- `BU-ADDCAP90-THIRD-D20-v1`：将合成后的 `add_cap90` 按 2/3、D20 按 1/3 组合。

另见 [五个 XGB 风险控制与 SPARE-B 研究策略](xgb_risk5/README.md)：包含 S1 ROLL252、S1 ORIG、V1、T5 和人行信贷修正口径的 SPARE-B，以及它们的子规则代码、流程和可回放快照。

三条子腿、上游模型和风险预算的固定标签及身份边界见 [策略标签登记](STRATEGY_LABELS.md)。

它们都是历史研究候选，**尚未确认稳健增量，也未认证实盘可用**。本目录的 `replay.py` 可从冻结信号与实际合约路径快照复现共同区间绩效；`source/` 保留上游子策略的原始研究代码，用于核对公式和数据血缘。上游原始因子、供应商数据和模型完整训练快照未随包发布，因此不能用 `source/` 独立重训模型或生成最新信号。

## 策略与子策略的 text 流程

```text
第一条：XGB 量价方向 + 期限结构强冲突过滤
  28 个量价特征
      → 30 / 35 / 40 / 50 日真实合约净收益预测
      → 每年重训；训练窗18个月；成熟标签；gain选Top20
      → 各期限分别计算扩展窗与252日滚动历史Z
      → 四期限及A/B分数均值 → ±0.45 滞回 → 原方向 D

  28量价 + 5期限结构特征
      → 按相同方式生成增强模型方向 E 及连续分数 Z_T
      → D × E < 0 且 |Z_T| > 0.45 时，原方向减半
      → 乘 Long15 目标预算 → strong_half = S

第二条：BU 对 SC 原油残差的90分位反转
  已完成的 BU、SC 收益
      → 因果滚动回归，构造 BU 相对 SC 残差
      → 极端残差状态机：90分位入场、50分位退出
      → 反转方向 × Long15 → res_event90 = R

  S + R → clip(S + R, −L, +L) → add_cap90 = C
  其中 L 为当日 Long15 目标预算

第三条：CMM S5−S1 状态动量
  61个原始因子（含部分相关特征和重复别名，见父研究）
      → 各因子过去6个月分成低至高五个状态
      → 最高状态 BU 日收益之和 − 最低状态 BU 日收益之和
      → 用过去5个126日区块、已成熟20日标签计算 ICIR
      → 每月选择正 ICIR Top30，因子历史Z等权平均
      → 当日综合分数正负 × L → D20目标仓位 = D

组合方式：
  SPARE-D20: room = max(L − |C|, 0)
             target = clip(C + clip(D, −room, +room), −L, +L)

  THIRD-D20: target = clip((2C + D) / 3, −L, +L)

执行与会计：
  信号日收盘后生成目标 → 下一交易日日盘标记09:15的首根
  15分钟柱开价作为成交代理 → 实际BU合约、低换月、10吨整手
  → 换月、变号或与当前敞口差≥0.10时调仓 → 15:00盯市
  → 每边每吨收取 1 + 0.000051 × 成交价 元
```

`THIRD-D20` 的 `2C/3 + D/3` 是**先合成的 C 与 D 之间**的配置：C 已经过 S、R 的净额相加与限幅，不等同于把三个原始信号直接各乘1/3。`SPARE-D20` 在 C 和 D 异向时也会用剩余额度抵消 C，不能描述为只在 C 空仓时接管。

`Long15` 的构造：按冻结路线此前连续60日同合约收益计算年化波动率，`L=min(1, 0.15/年化波动率)`。它限制的是**目标**；由于整手、价格变动和0.10调仓阈值，实际盯市敞口可能超过该上限。

## 同窗绩效

2024-04-02 至 2026-12-09，共652个交易日；100万元起始权益，净收益已扣模拟费用。`early` 和 `legacy` 是原策略的两种启动历史，窗口高度重叠，不是独立实验。

| 方案 | 口径 | 净收益 | 年化 | Sharpe | 最大回撤 | 平均绝对敞口 |
|---|---|---:|---:|---:|---:|---:|
| 买入持有 | 两者相同 | +51.64% | 17.46% | 0.713 | −21.78% | 98.39% |
| add_cap90 | early | +88.88% | 27.86% | 1.688 | −13.09% | 59.57% |
| **SPARE-D20** | early | **+121.28%** | **35.93%** | 1.930 | −12.72% | 67.96% |
| THIRD-D20 | early | +91.14% | 28.45% | **1.987** | **−6.35%** | 48.11% |
| add_cap90 | legacy | +147.42% | 41.93% | 2.391 | −6.20% | 59.20% |
| **SPARE-D20** | legacy | **+191.77%** | **51.26%** | **2.612** | −8.79% | 67.67% |
| THIRD-D20 | legacy | +125.84% | 37.01% | 2.495 | −6.59% | 47.97% |

SPARE 的相对增量在60/120日块 Bootstrap 的同时区间均跨零；组合整体延迟一个交易日后，early / legacy 净收益为 +76.0% / +105.8%，分别低于同场景 add_cap90 的 +83.6% / +118.5%。两组历史均被反复用于策略研究，不能称为独立前瞻结果。详情包括相对同敞口的诊断，见 [研究报告](RESEARCH_REPORT.md)。

净值和目标仓位：[early](data/equity_positions_early.png) · [legacy](data/equity_positions_legacy.png)。

## 运行冻结快照回放

```sh
cd 沥青/addcap90_cmm
python -m pip install -r requirements.txt
python replay.py --output output
python -m unittest discover -s tests -v
```

`output/daily.csv` 和 `output/metrics.csv` 是本次运行生成的文件；不要将其与 `results/` 下归档的历史结果混淆。测试会用冻结目标和相同账户重放 base / double / delay 三个场景，核对净收益、年化、Sharpe、回撤、敞口和费用。数据快照仅到 2026-12-09，没有自动更新行情或生成盘前信号的功能。

## 代码和数据索引

| 文件 | 内容与边界 |
|---|---|
| [replay.py](replay.py) | 可执行的两种组合与同账户真实合约路径重放 |
| [data/sublegs.csv](data/sublegs.csv) | `strong_half`、`res_event90`、`Long15`、`C`、`D20` 的逐日冻结目标 |
| [data/targets.csv](data/targets.csv) | 父研究冻结目标，用于逐日核验 |
| [data/path.csv](data/path.csv) | 冻结合约路径与成交代理；回放只截取共同区间 |
| [source/xgb_route_original.py](source/xgb_route_original.py) · [source/xgb_model_original.py](source/xgb_model_original.py) | 四期限 XGB 训练及28项量价特征 |
| [source/xgb_mapping_original.py](source/xgb_mapping_original.py) · [source/conflict_filter_original.py](source/conflict_filter_original.py) | 分数、滞回、期限结构冲突过滤 |
| [source/reversal_original.py](source/reversal_original.py) · [source/addcap90_original.py](source/addcap90_original.py) | BU-SC残差反转及 add_cap90 |
| [source/cmm_original.py](source/cmm_original.py) · [source/cmm_ensemble_original.py](source/cmm_ensemble_original.py) | S5−S1、成熟标签筛选及 D20 映射 |
| [source/contract_ledger_original.py](source/contract_ledger_original.py) · [source/ensemble_original.py](source/ensemble_original.py) | 父账本和集成实验原始代码 |
| [results/](results/) | 共同期绩效、配对统计、诊断及父验证记录 |

`source/*_original.py` 原样保留历史研究相对导入，引用的其他本地 run 和数据未全部打包；它们是源码档案，不是本目录自包含的实时策略。可执行回放请使用 `replay.py`。

## 限制

上游数据发布时间、历史修订、真实盘口成交、容量和保证金尚未完整认证；`09:15` 柱的开价是历史成交代理，不代表实盘必能以该价成交。两种 early/legacy 初始化结果不可拼接或当作独立验证。任何未来表现均未评估。

### 后续 XGB 研究候选

[R2 FIX4、修正口径 V1（M5＋U1）和 R2＋七相位风险层](r2_m5_phase7_v1/README.md)：同窗口历史绩效、冻结目标回放、来源代码与研究限制。长期基准仍为 [S1 ROLL252](xgb_risk5/README.md)。
