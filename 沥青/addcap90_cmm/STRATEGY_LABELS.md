# add_cap90 + CMM D20 策略标签登记

以下标签用于固定本目录的研究规格，便于后续讨论和复验。除明确注明的历史研究 ID 外，子腿标签是本次为本目录新登记的标识，并非声称父研究先前已经使用过同名正式标签。所有版本均为历史研究或影子候选，未获实盘认证。

| 层级 | 冻结标签 | 对应变量 / 含义 | 关键定义与来源 |
|---|---|---|---|
| 上游模型 | `BU-XGB-PV28-H30-35-40-50-ZH045-v1` | 原量价 XGB 方向 `D` | 28量价特征，30/35/40/50日真实合约净收益预测；年度18月窗、gain Top20；四期限扩展/滚动252日Z与A/B均值，±0.45滞回。父研究组别 `base`；[训练](source/xgb_route_original.py)、[映射](source/xgb_mapping_original.py) |
| 上游过滤模型 | `BU-XGB-PV28-TS5-H30-35-40-50-ZH045-v1` | 增强方向 `E` 与连续分数 `Z_T` | 在原28列加入5个期限结构代理、同四期限训练和分数映射。父研究组别 `T`；用于冲突判断，不单独计作三条交易腿 |
| 第一子腿 | `BU-LEG-XGB28-TS5-STRONGHALF-v1` | `strong_half = S` | 方向 `D×E<0` 且 `abs(Z_T)>0.45` 时，原方向减半，否则保持原方向；再乘当日 `Long15`。对应父研究 `BU-CONFLICT-FILTER-v1` 的 `strong_half`；[代码](source/conflict_filter_original.py) |
| 第二子腿 | `BU-LEG-BUSC-RES-EVENT90-v1` | `res_event90 = R` | BU相对SC的残差反转；历史90分位入场、50分位退出，按父事件状态机和 `Long15` 得目标仓位。仅交易BU，SC用于构造信号。对应父研究 `BU-REVERSAL-MATURATION-v1` 的 `res_event90`；[代码](source/reversal_original.py) |
| 两腿组合 | `BU-ADDCAP90-v1` | `add_cap90 = C` | `C=clip(S+R,−L,+L)`，`L=Long15`。对应父研究 `BU-ADDCAP-REFINE-v1` 的 `add_cap90`；[代码](source/addcap90_original.py) |
| 第三子腿 | `BU-LEG-CMM-S5S1-W6-K30-ICIR630-H20-v1` | `D20 = D` | CMM S5−S1，6个月形成窗、正ICIR Top30、5个126交易日区块（630个交易日，约2.5年）、20日预测标签，每月重选；符号乘 `Long15`。父研究 `BU-CMM-S5-S1-GRID-v1` 中参数键 `W6_K30_H20_B5`；[代码](source/cmm_original.py) |
| 风险预算 | `BU-RISK-LONG15-RV60-v1` | `L = Long15` | 父版按过去60日同合约收益估计年化波动率，`L=min(1,0.15/年化波动率)`；是目标预算而非实际持仓硬上限；[代码](source/contract_ledger_original.py) |
| 最终集成 | `BU-ADDCAP90-SPARE-D20-v1` | `spare_D20` | `room=max(L−abs(C),0)`；`clip(C+clip(D,−room,+room),−L,+L)`；[回放](replay.py) |
| 最终集成 | `BU-ADDCAP90-THIRD-D20-v1` | `third_D20` | `clip((2C+D)/3,−L,+L)`；[回放](replay.py) |

## 身份边界

- 上表第一子腿是**已带期限结构强冲突减半和 Long15 预算的目标仓位**；`BU-XGB-PV28-H30-35-40-50-ZH045-v1` 是它的上游方向模型，两者不是同一策略。
- 第二子腿是 `res_event90`，不是阈值80分位的 `res_event80`；两者不得混用。
- 第三子腿的630日是**五个126日ICIR区块**，不是自然日或固定2.5日历年；20日是筛选用未来收益标签期限，不是每笔固定持有20日。
- `early` / `legacy` 是上述标签下两种历史启动与预热路径，不是两项相互独立的策略；引用绩效和逐日信号时必须注明面板。
- 信号假定在t日收盘后可用、t+1日盘标记09:15的15分钟柱开价为成交代理。真实成交、历史发布时间和修订仍未完成认证。
- 发布快照截至2026-12-09。子腿标签标识的是规格，并不意味着本仓库包含完整上游数据、可单独重训或可产生最新信号。

## 三腿关系

```text
BU-XGB-PV28-H30-35-40-50-ZH045-v1 ─┐
BU-XGB-PV28-TS5-H30-35-40-50-ZH045-v1 ─┴→ BU-LEG-XGB28-TS5-STRONGHALF-v1 ─┐
BU-LEG-BUSC-RES-EVENT90-v1 ────────────────────────────────────────────────────┴→ BU-ADDCAP90-v1 ─┐
BU-LEG-CMM-S5S1-W6-K30-ICIR630-H20-v1 ─────────────────────────────────────────────────────────────┼→ SPARE-D20
BU-RISK-LONG15-RV60-v1 ────────────────────────────────────────────────────────────────────────────┴→ THIRD-D20
```

`BU-RISK-LONG15-RV60-v1` 同时用于各子腿目标与最终合成；流程图为简写，不表示仅在最终组合时应用风险预算。
