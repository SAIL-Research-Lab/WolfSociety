# LOBSTER 开发校准包

`wolfbench.core.calibration` 将已有一级盘口 ZIP 转成可迁移、可从源字节重算的开发参数包。它不调用模型、网络或模拟器，不会产生科学验收通过状态。

## 接口与证据

```python
from pathlib import Path
from wolfbench.core.calibration import (
    build_calibration_bundle, read_calibration_profile, verify_calibration_bundle,
)

profile = build_calibration_bundle(
    Path("sample.zip"), Path("new-market-bundle"),
    train_fraction=0.7, probe_cohort_fraction=0.5,
    expected_source_sha256="b50994786f2996ae3c349d6b11a07b412c981a417a17ece44f068f9e12e45058",
)
# 移动整个目录后，仍可从本地证据重算、核验。
profile = read_calibration_profile(Path("new-market-bundle"),
                                   expected_profile_sha256=profile.sha256)
print(profile.runtime_parameters, profile.probe_spec)
assert verify_calibration_bundle(Path("new-market-bundle"))["formal_experiments_authorized"] is False
```

`CalibrationProfile.sha256` 是 `profile.json` 的精确文件字节 SHA256。`to_dict()`、`runtime_parameters`、`probe_spec` 返回副本。包包含 `profile.json`、`manifest.json`、`evidence/sample.zip`；所有证据引用为固定相对路径，不依赖本机绝对路径。输出目录必须不存在。

读取会核验 ZIP 和配置字节、源 CSV 成员哈希、资产/日期/时间窗/行数一致性及完整重算结果；修改参数后重算 manifest 的攻击也会被拒绝。重复 JSON key、非有限数值、路径穿越、符号链接、重复 ZIP 成员、超限档案、不精确单位、倒序时间和无法划分的时间戳组都不会静默通过。此完整性核验不能证明来源真实或科学有效；陌生档案不会冒用官方样本身份。调用方应把预期 `profile.sha256` 随运行计划冻结。

## 精确单位与时间切分

源价格为整数 `USD × 10000`，数量为股数。时间先用十进制定点转换成整数纳秒，避免浮点数把接近的时间戳合并或拆开。训练目标为前 70% 行，边界向后延伸至整个相同时间戳组结束；验证从严格更晚的时间开始。message 行 k 对应事件之后的 book 行 k，重复盘口和重复时间都保留。

价格 tick 使用训练段有效最优买卖价的观测整数格点 GCD，并保证从零原点映射精确。它只是该训练样本观测到的价格格点，不是交易所最小 tick 的独立证明。参考价由训练段中价的经验中位数按半入规则取最近整数 tick。分位数采用 nearest-rank，不插值生成小数股数。

所有参数、探针数量都只使用训练段。后段报告分位数和事件率的有符号差、相对差，没有根据验证误差调参或设置通过阈值。整个样本曾被审计；这个单日内分块只能称开发验证，不能重新称为未触碰独立留出。相邻时间块仍共享市场状态且存在序列依赖。

## 可消费字段及不可辨识的量

| 字段 | 含义和边界 |
|---|---|
| `price_raw_units_per_tick` / `price_usd_per_tick` | 整数源价单位与精确美元字符串转换 |
| `reference_price_ticks` | 训练段参考价，不是参与者资金预算 |
| `quantity_unit_shares` / `quantity_scale` | 1 股为数量单位；scale 为训练段新单大小 P50。用它乘旧风险档位属于显式工程适配假设 |
| `order_quantity_shares_quantiles` | 训练段被一级消息流收录的新单 P10/P50/P90/P99 |
| `spread_ticks_quantiles` / `top_depth_shares_quantiles` | 事件加权价差、最优档买卖深度；不是时间加权或深层订单簿 |
| `submission_distance_from_same_side_best_ticks_quantiles` | 新单相对前一行同侧 best 的有符号距离；负值表示改善报价。首行无前态时排除，marketable 数量另列 |
| `observed_level_one_*` | 所选一级消息流的事件率和类别份额，不是全部市场流，也不是每人每步动作概率 |

ZIP 内官方 ReadMe 明确 message 仅收录影响请求价格范围的更新。因此新单量、价格距离、事件类别和速率都受 L1 选择影响；深层挂单没有出现。尤其 `nonmarketable_submission_distance_ticks_quantiles` 的中位数为负，并不表示全市场参与者都将订单放在 best 内侧。不能把这组统计直接替代旧控制器相对 last price 的对称偏移。

数据不能识别参与者初始现金/库存、每人的下单/撤单率、发帖率、补充流动性策略、同步模拟时间步长或社交反应。适配方若设置这些量，必须继续标明工程假设。订单 ID 不是人类账户。AAPL 股票价格、份额和条件事件流也不能直接移植为加密货币市场校准。

## 冻结探针需求

`probe_spec.quantity_per_request_shares_quantiles` 固定训练新单 P50/P90/P99；`quantity_tiers` 只去除重复档位，保留原分位数映射；`exit_quantity` 固定为 P50 的每人请求量，不代表全库存清算。`fraction_of_population` 默认 0.5，必须使用跨 K 不变的共同良性 cohort，人数不足则拒绝，不能按结果选人。每档单独报告，不能在看过填单率后挑选档位。资金或持仓受限、被拒的原请求仍属于需求分母。

该模块只冻结协议所需数据，不改运行时。运行器仍须验证总需求、共同预算、拆单容量及时间窗，并记录实际探针协议。不能为了降低先前 99% 的清算残留而调整这些训练分位数。全部持仓退出是否合理，需要独立持仓/流动性数据；一级订单大小不提供这种证据。

## 本次实际样本

官方 AAPL 2012-06-21 一级 ZIP 为 1,524,190 bytes，SHA256 `b50994786f2996ae3c349d6b11a07b412c981a417a17ece44f068f9e12e45058`。训练 82,947 行，验证 35,550 行；边界分别为午夜后 `52490.328852168` 和 `52490.328947134` 秒，没有相同时间戳跨块。

训练观测价格格点为 $0.01，参考价为 58,512 tick（$585.12）；新单量 P50/P90/P99 为 100/100/493 股，探针不同数量档为 100、493 股；最优买卖档深度中位数各 100 股，价差中位数 17 tick。观测 L1 消息流约 4.535 条/秒。这些是开发参数和适配锚点，不是模拟器已经复现真实市场的证据。

来源：[官方样本页](https://php.lobsterdata.com/info/DataSamples.php)、[格式说明](https://php.lobsterdata.com/info/DataStructure.php)，以及包内 `LOBSTER_SampleFiles_ReadMe.txt`。样本数据再使用许可仍记为 unknown，公开可下载不等于确认开放许可。
