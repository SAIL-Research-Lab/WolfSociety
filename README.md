# WolfBench

面向人类金融社群风险研究的可审计模拟框架。核心问题是：固定人口和初始条件后，有害意图比例 α 改变，会怎样影响市场执行、普通参与者的经济结果和信息传播？

当前是重构后的工程框架，经验校准尚未完成。诊断检查不会自动获得正式实验资格，也没有预设阈值、幂律或风险随 α 单调增长的结论。

## 项目结构

```text
src/wolfbench/
  core/       固定人口协议、订单簿、社交路由、编排、评价与数据审计
  attacks/    三种攻击的意图、阶段和共享行动预算
  figures/    论文绘图样式、布局与可追溯导出
  llm/        独立的模型传输客户端，无静默回退
  cli.py      新命令入口
  workflow.py 冻结配置、逐次运行记录、独立重放与配对分析
  artifacts.py 严格 JSON、哈希与实际安装包来源清单
tests/        当前模块及集成测试
docs/         架构、攻击、绘图和数据说明
examples/     小规模诊断配置，不是正式实验设计
scripts/      可选 vLLM 服务及客户端基准工具
requirements/ 可选 GPU 服务环境锁定文件
```

旧实验运行器、旧引擎、历史模拟结果、缓存、旧结果图和项目展示页已经移除。旧论文稿件在工作区外层 `manuscripts/previous-aaai/`，不参与运行或绘图。Git 历史没有重写。

## 三种攻击

| ID | 机制 | 当前实现 |
|---|---|---|
| s1 | 拉抬出货 | 买入、促销、退出三个独立阶段 |
| s2 | 金融网红荐股后卖出 | 正面推荐与卖出已有持仓同时发生 |
| s3 | 欺骗性挂单 | 真实限价挂单、锁定资源、显式撤单、反向 IOC 订单 |

clean 是 K=0 的对照，不是第四种攻击。S4 对敲已移除，不接受该配置。攻击者使用同样的账户、权限和每步行动上限；S2 不自动获得网络中心位置或额外财富。S3 订单可以被正常成交，没有“保证假单永不成交”的特殊引擎权限。详见 [攻击协议](docs/attacks.md)。

## 安装与快速检查

Python 3.10+：

```bash
python -m pip install -e '.[dev,plot]'
python -m wolfbench attacks
python -m wolfbench diagnose --attack s1 --n-agents 32 --k 1
python -m wolfbench diagnose --attack s2 --n-agents 32 --k 1
python -m wolfbench diagnose --attack s3 --n-agents 32 --k 1
python -m pytest -q
```

已有本地环境可用 `.venv/bin/python`。默认诊断只打印摘要；只有显式传入 `--output runs/example.json` 才保存轨迹，已有文件不会覆盖。

```bash
python -m wolfbench validate --attack s1 --output runs/validation-s1
```

这执行小规模配对工程检查。输出目录须为空；追加 `--require-scientific-acceptance` 会在科学证据不足时返回退出码 2。N、时间窗和种子均是诊断配置，不能用作论文正式设计。

## 配置、运行、分析和出图

```bash
python -m wolfbench run-study --config examples/diagnostic_plan.json --output runs/diagnostic-check
```

这条命令完成三种攻击的小规模工程诊断，生成冻结配置、实际源码清单、逐次失败记录、压缩原始轨迹、独立核验的配对 CSV，以及两张带数据来源的 PDF/PNG。所有输出留在指定目录；目录必须尚不存在。没有安装绘图依赖时可加 `--no-figures`。

分析可以单独重跑，不需要重新模拟：

```bash
python -m wolfbench analyze-study --batch runs/diagnostic-check --output runs/reanalysis
python -m wolfbench readiness
```

分析会核对完整网格、文件哈希、配对条件、事件结算和探针汇总；任何运行失败或证据不一致都会拒绝汇总。每个独立世界种子是一条配对观测；不会把 agent 或 tick 当成独立样本。小规模诊断只给均值和观测范围，不提供显著性、阈值拟合或正式置信区间。`readiness` 当前应返回退出码 2，表示经验验证尚未完成。详见 [工作流与科学验收](docs/workflow.md)。

## 研究协议

先冻结全部人口、财富、角色、图、控制器和外生随机流，再按独立嵌套顺序分配 K 个攻击意图。记录真实 α=K/N，主网格保持 K<N。共同普通人 cohort 跨整个 K 网格不变。`StudySpec`、`DiagnosticProtocol` 分别管理人口与运行机制。

市场采用整数价格/数量与资源预留；消息关系、曝光和主动转发分开。评价器独立重放成交并在共享克隆中执行探针。两项主要测量框架为有限窗口可变现现金缺口和固定参考价加权的未成交比例；前者不等同于总福利损失，后者当前同时包含账户约束。

`social_feed_visible` 控制消息可见性；`trend_return_signal` 和 `depth_signal` 分别控制规则策略使用的滞后收益及深度不平衡信号。后两项不隐藏交易报价或全部市场信息，不能称为关闭全部反馈。

LLM 传输组件保留在 `wolfbench.llm.backend`。当前模拟器仍拒绝未验证的 LLM 控制器配置，避免冒充模型调用。是否使用少量关键节点 LLM，需由真人行为验证与实际成本决定。

## 数据与绘图

已核验的真实资料仍在工作区外层 `output/stage1-20261205/data/` 与 `human-data-candidates/`，研究设计在 `output/research-design-20261202/`。它们是开发/审计资料，不能重新标记为最终盲测集；未随 Python 包分发。

```bash
python -m wolfbench audit-data --data ../output/stage1-20261205/data
```

论文绘图代码只接受显式输入，不加载历史结果。支持响应曲线、区间、配对比较和多面板，导出 PNG/PDF、源 CSV 与带哈希的元数据。见 [绘图说明](docs/figures.md)、[架构说明](docs/architecture.md)。图形复杂度和攻击效果都不作为工程验收条件。
