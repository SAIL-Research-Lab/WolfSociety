# 论文与公开代码核查：金融社群的持续行为调整

核查日：2026-12-07。只核查论文和指定版本的相关源文件，未运行上游实验，不声称复现了上游结果。Smallville（通常称“斯坦福小镇”）是 Generative Agents 的演示环境，不是另一篇独立论文。

| 来源 | 核查得到的事实 | 本项目的取舍 |
|---|---|---|
| [Generative Agents，2023](https://arxiv.org/html/2304.03442v2) §4–6 | 保存经历，按近期性、重要性、相关性检索；反思引用记忆；规划与现场反应衔接；评估包括行为可信度和组件消融 | 引入可追溯经历、检索、主观反思与持续意图；不把可信度评价当作人类金融行为验证 |
| [TwinMarket，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/file/5bf234ecf83cd77bc5b77a24ba9338b0-Paper-Conference.pdf) §3–6、附录 B/E | 信念—目标—行动循环，交易和社交反馈，异质投资者；主要市场验证采用 100 个 GPT-4o 代理，另有扩展性研究；已有谣言、负面信念传播和极端事件实验 | 借鉴持续信念修订和多层验证；“金融版小镇＋谣言崩盘”本身不足以构成新颖贡献 |
| [AI Simulations Grounded in Rich Self-Reports…，2026 v4](https://arxiv.org/abs/2411.10109v4)；2024 v1 原题为 Generative Agent Simulations of 1,000 People | 1,052 人的访谈、问卷和留出响应；较丰富的自述改善部分任务与分布失真，但未改善有激励的经济选择，也未消除经济游戏中的过度理性 | 保留金融任务上的独立真人验证；不能从一般问卷效果推断交易行为有效 |
| [Interpreting Emergent Extreme Events in Multi-Agent Systems，2026 v2](https://arxiv.org/abs/2601.20538v2) 摘要 | 用行动层面的 Shapley 归因分析极端事件的时间、主体与行为贡献 | 不声称首次解释“谁、何时、哪些行为造成崩塌”；本项目重点放在预设干预能否区分信息外溢与行为反馈机制 |

## 已核查的代码版本

| 仓库 | 固定 commit | 许可证 | 阅读范围 |
|---|---|---|---|
| [joonspk-research/generative_agents](https://github.com/joonspk-research/generative_agents/tree/fe05a71d3e4ed7d10bf68aa4eda6dd995ec070f4) | `fe05a71d3e4ed7d10bf68aa4eda6dd995ec070f4` | Apache-2.0 | README、LICENSE、perceive/retrieve/reflect/plan、associative_memory |
| [FreedomIntelligence/TwinMarket](https://github.com/FreedomIntelligence/TwinMarket/tree/de5f2446fcba0d0aba533a6adaede034160e29b4) | `de5f2446fcba0d0aba533a6adaede034160e29b4` | MIT | README、LICENSE、Agent、trading_agent、matching_engine、recommender、simulation 的相关部分 |

这些是核查时的仓库版本，不是已核实的会议实验 release。TwinMarket 的旧仓库 `TobyYang7/TwinMarket` 指向上述新仓库。原始文件快照与文件级 blob SHA 记在本次交付的 `REFERENCE_MANIFEST.json`；生产包未导入或运行这些上游代码。新认知模块为独立实现。

具体差异影响复现解释：

- Generative Agents 论文说明三项检索权重均取 1；所核查代码 `retrieve.py::new_retrieve` 使用额外权重 `[0.5, 3, 2]`，近期性实现也有按记录顺序计算的部分。这里借鉴检索结构，明确声明自己的算法和参数，不标为论文原样复现。[固定源码](https://github.com/joonspk-research/generative_agents/blob/fe05a71d3e4ed7d10bf68aa4eda6dd995ec070f4/reverie/backend_server/persona/cognitive_modules/retrieve.py)
- `reflect.py` 生成带证据指针的主观概括；`plan.py` 处理长程规划、细化与反应。本项目保留证据指针，但将反思合入已有规划调用，不复制多轮问答开销，也不声称实现了完整的层级日程规划。[反思源码](https://github.com/joonspk-research/generative_agents/blob/fe05a71d3e4ed7d10bf68aa4eda6dd995ec070f4/reverie/backend_server/persona/cognitive_modules/reflect.py)、[规划源码](https://github.com/joonspk-research/generative_agents/blob/fe05a71d3e4ed7d10bf68aa4eda6dd995ec070f4/reverie/backend_server/persona/cognitive_modules/plan.py)
- TwinMarket `trading_agent.py` 的日循环调用 `_update_belief` 并将结果写回 `self.belief`，还有信息收集、论坛行动与最终交易决策。我们采用“本人经历→信念修订→意图→执行”的分层，保留自己的严格结构验证与调用审计。[固定源码](https://github.com/FreedomIntelligence/TwinMarket/blob/de5f2446fcba0d0aba533a6adaede034160e29b4/trader/trading_agent.py)
- TwinMarket 论文中的动态社交机制、推荐和集合竞价具有特定假设。本项目主实验固定潜在网络，采用有限账户的连续订单簿；不能同时更换网络、市场制度和控制器后，把差异全部解释为“更真实”。上述仓库的 `trader/recommender.py` 是股票组合推荐器，不能仅凭文件名将它当成完整社交推荐机制。[源码](https://github.com/FreedomIntelligence/TwinMarket/blob/de5f2446fcba0d0aba533a6adaede034160e29b4/trader/recommender.py)

TwinMarket 涉及 Xueqiu、Guba、CSMAR 等数据；论文使用过，不等于本项目已经取得对应数据、许可和独立留出集。其风格事实、误差与相关性检验可以借鉴为验证项目，但不能单凭价格拟合证明人类行为有效，也不能排除预训练中获知历史事件的可能性。

## 研究定位判断

金融领域早已研究抛售—价格下降—进一步抛售的反馈，因此“共同市场可以跨群传播风险”也不能单独作为新发现。Cifuentes、Ferrucci、Shin（2005）研究机构约束下的流动性传染；Cont、Schaanning（2017）分析共同资产持仓的间接传染；Nematzadeh 等（2014）已讨论社群结构对强化传播的双重作用。[流动性传染](https://www.bankofengland.co.uk/working-paper/2005/liquidity-risk-and-contagion)、[间接传染](https://www.norges-bank.no/aktuelt/publikasjoner/Working-Papers/2017/22017/)、[PRL 社群传播](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.113.088701)

本项目的候选增量应是：在有独立人类证据的散户行为下，识别**社群连接如何改变自愿退出/承接反馈的启动条件及受害范围**，并用跨消息通道、反馈干预和留出预测排除纯市场抛售模型的解释。这个组合是否足够新，仍取决于具体结果和更完整的投稿前检索；当前不能宣称首次或已有 Nature 级发现。

“搭一个更复杂的小镇”是工具目标。论文应集中回答一种有条件、可推翻的机制：社交分隔阻断直接消息之后，共同价格与有限承接是否仍使普通人的适应行为扩大损害。具体识别与否证条件见 [研究路线](research_route.md)。

以 Nature Communications 为目标比较适合当前“集体风险机制＋受控计算实验”的方向，这是选题判断，不是录用预测。该刊强调学科内的重要进展，以及数据质量、结论支持和适当对照；Nature Human Behaviour 更直接面向人类个体与集体行为的重大见解。若选择后者，真人行为证据应是主结果的一部分。[NC 范围](https://www.nature.com/ncomms/aims)、[NC 审稿标准](https://www.nature.com/ncomms/for-reviewers/writing-your-report)、[NHB 范围](https://www.nature.com/nathumbehav/aims)
