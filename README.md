# WolfBench

面向人类股票社群风险研究的可审计模拟框架。核心问题是：在交易风格不同的散户组成的社群中，有害者比例增加如何造成集体损害，社群结构何时隔离风险、何时通过局部强化和跨群传播放大风险？

当前是重构后的工程框架，经验校准尚未完成。诊断检查不会自动获得正式实验资格，也没有预设阈值、幂律或风险随 α 单调增长的结论。

0.9 保留 [Generative Agents / TwinMarket 的论文与代码核查](docs/literature_integration.md)、[研究路线与论文证据设计](docs/research_route.md) 和 [可追溯的记忆、检索、反思框架](docs/cognitive_society.md)，继续减少重复扫描、复制和检索。完整规模 CPU/Mock 对照各两次，耗时均值 **94.09 → 72.88 秒，进一步提速 1.29 倍**；相对最初历史测量累计约 6.21 倍，未达到 100 倍。完整轨迹改用分块 Zstandard，**78.95 → 33.41 MB，缩小 57.7%**，解决上一版压缩文件增大的问题；运行峰值内存下降约 28–31%。九类科学输出一致，旧 gzip 证据仍可读取。复现方法、测量范围和 vLLM 调用链见 [性能与验收](docs/performance.md)。

认知层显式开启；默认路径与原实验协议保留。研究路线中的真人验证、市场留出与反馈阻断试验尚未完成，不能将候选设计当作已有发现。

## 当前环境入口：股票社群

`society` 是新版环境入口：200 名散户、五类各 40 人、有限资金的外部市场、10 个交易日预热＋30 个交易日观察。三种主拓扑和随机重连对照均保持逐人入出度、边数与弱连通。0.6 新增自主决策模式：LLM 选择交易、撤单、发言、信任修订与策略时机，保留自己的成交经历和简短记忆。控制器覆盖可从少量节点扩展到全部散户，与 α 独立。原规则主扫描＋少量 LLM 复核作为受控参考计划保留；正式采用何种覆盖须经行为验证。旧 `diagnose` / `run-study` / `run-handoff` 保留为历史工程协议的回归入口，不能当作新版实验。

```bash
python -m wolfbench society plan --inputs examples/stock_society_inputs.json --output campaign.json
python -m wolfbench society check --inputs examples/stock_society_inputs.json --output runs/society-check --k 0 40
python -m wolfbench society analyze --batch runs/society-check --output runs/society-analysis
```

第一条只生成 490 个规则世界＋65 个混合复核世界的计划，不运行实验。规则部分包含 300 个主实验、150 个消融及 40 个局部市场通道实验。第二条只做两个工程检查世界，默认不调用 LLM。输入示例使用公开转发图的派生结构统计和公开行情中的交易日期，不附带原始用户 ID。行为参数、真实市场与传播的独立验证仍待完成。详细协议、复核预算、边界和验收方法见 [股票社群环境](docs/stock_society.md)。

完整 CPU 工程验收入口：`python scripts/check_society_protocol.py --output runs/protocol-check --workers 2`。它先检查全部 20 个开发网络，再用一个开发种子跑 24 个完整时段世界，核验三项消融、局部通道实验与社会信息关闭后的跨图轨迹一致性；不启动正式矩阵。

自主金融沙盒的说明与真实模型命令见 [自主金融社群](docs/autonomous_society.md)。可先运行：

```bash
python -m wolfbench society autonomy-plan --inputs examples/stock_society_inputs.json --output runs/autonomy-pilot
python scripts/check_society_controllers.py --protocol autonomy --output runs/autonomy-check --workers 2
```

第一条只准备 20 人、1＋6 日、阶段建议与开放策略的候选对照，全散户 LLM 请求上界 3,120；第二条用 Mock 完成工程审计，真实请求为零。`society trace` 可导出单个参与者的计划、所见消息、记忆与实际成交。开放策略没有预定攻击阶段，但继续遵守账户、传播与活动预算。整个研究的真实请求硬上限仍为 40,000。

## 项目结构

```text
src/wolfbench/
  society/    股票社群：日历、异质计划、受控拓扑、有限外部市场、稀疏 LLM、预算与验收
  core/       固定人口协议、订单簿、社交路由、编排、评价与数据审计
  attacks/    三种攻击的意图、阶段和共享行动预算
  figures/    论文绘图样式、布局与可追溯导出
  llm/        模型传输与批量候选动作控制器，无静默回退
  cli.py      新命令入口
  workflow.py 冻结配置、逐次运行记录、独立重放与配对分析
  handoff.py  真实数据约束下的规则/Mock/vLLM工程试跑与预算
  artifacts.py 严格 JSON、哈希与实际安装包来源清单
tests/        当前模块及集成测试
docs/         架构、攻击、绘图和数据说明
examples/     股票社群冻结设计、开发参数与旧诊断配置；计划不等于实验结果
scripts/      可选 vLLM 服务及客户端基准工具
requirements/ 可选 GPU 服务环境锁定文件
```

旧实验运行器、旧引擎、历史模拟结果、缓存、旧结果图和项目展示页已经移除。旧论文稿件在工作区外层 `manuscripts/previous-aaai/`，不参与运行或绘图。Git 历史没有重写。

## 三种攻击

| ID | 机制 | 当前实现 |
|---|---|---|
| s1 | 拉抬出货 | 受控模式下买入、促销、退出三个独立阶段 |
| s2 | 金融网红荐股后卖出 | 正面推荐与卖出已有持仓同时发生 |
| s3 | 欺骗性挂单 | 真实限价挂单、锁定资源、显式撤单、反向 IOC 订单 |

clean 是 K=0 的对照，不是第四种攻击。S4 对敲已移除，不接受该配置。攻击者使用同样的账户、权限和每步行动上限；S2 不自动获得网络中心位置或额外财富。S3 订单可以被正常成交，没有“保证假单永不成交”的特殊引擎权限。详见 [攻击协议](docs/attacks.md)。

自主模式的 `open` 是开放策略条件，沿用交易、撤单、发言与转发这些动作，不是新增第四套攻击脚本。普通人与有害意图者同样可以改策、等待、拒绝或停止；赋予意图不等于保证攻击实施或成功。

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

新增 `run-handoff` 支持明确的规则、Mock 和真实 vLLM 工程试跑。模型在合法候选动作中选择，选择结果真实进入撮合；失败不会回退规则。原 `run-study` 继续用于规则诊断。少量关键节点 LLM 是否能够代表人类行为，仍需真人数据和实际 GPU 验证。

公开历史数据、无攻击市场拟合、新版分档探针、CPU 验证和服务器命令见 [校准与 GPU 交付](docs/gpu_handoff.md)。该流程分别报告工程状态和科学资格；不会因为模型跑通就自动授权正式实验。

## 数据与绘图

已核验的真实资料仍在工作区外层 `output/stage1-20261205/data/` 与 `human-data-candidates/`，研究设计在 `output/research-design-20261202/`。它们是开发/审计资料，不能重新标记为最终盲测集；未随 Python 包分发。

```bash
python -m wolfbench audit-data --data ../output/stage1-20261205/data
```

论文绘图代码只接受显式输入，不加载历史结果。支持响应曲线、区间、配对比较和多面板，导出 PNG/PDF、源 CSV 与带哈希的元数据。见 [绘图说明](docs/figures.md)、[架构说明](docs/architecture.md)。图形复杂度和攻击效果都不作为工程验收条件。
