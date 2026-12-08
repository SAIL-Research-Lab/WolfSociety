# 持续经历、记忆检索与反思：0.7 工程协议

2026-12-07。继承 [0.6 自主接口](autonomous_society.md)，新增独立实现的认知模块。它借鉴 Generative Agents 与 TwinMarket 的部分思路，不是这两个系统的完整复现；不要求所有世界使用 LLM。研究设计与正式实验门槛见 [研究路线](research_route.md)。

```mermaid
flowchart LR
    A[实际收到的消息 / 本人成交与撤单回执] --> B[有界个人经历档案]
    B --> C[近期性 + 重要性 + 词项相关性检索]
    C --> D[一次 LLM 决策]
    D --> E[主观信念 / 持续意图 / 可引用证据的反思]
    E --> B
    D --> F[有期限的条件交易与社交计划]
    F --> G[共同执行器与有限资金订单簿]
    G --> A
```

## 代码职责

| 文件 | 负责什么 |
|---|---|
| `society/cognition.py` | `CognitionConfig`、有界 `ExperienceMemory`、确定性检索、反思资格、引用权限 |
| `society/autonomy.py` | 兼容原 `DecisionProtocol`，新增 `CognitivePlan`；原账户/撤单/计划执行权限保留 |
| `society/llm.py` | 单次调用输出计划＋可选反思；严格 JSON、配置/提示/schema 身份、持久化调用总账 |
| `society/runtime.py` | 将本人回执和实际曝光送入个人档案；只在已有规划触发时检索；预热状态包含认知状态 |
| `society/autonomy_validation.py` | 从保存的账本、曝光和此前计划重放档案，核对检索内容、资格、前序意图与证据 |
| `scripts/audit_society.py` | 不导入模拟器的来源/时间/身份/引用审计；不判断自然语言反思是否正确 |
| `society/design.py` / `validation.py` | 候选认知对照矩阵、各自无攻击基线、只改一个因素的差分比较 |
| `society/trace.py` | 研究者可读的所见、检索、反思、计划和执行记录；不作为主体输入 |

## 已实现的语义

默认关闭新增认知层。启用后，每人最多保存 512 条经历，最多检索 8 条；可配置上限为 2,048/16。条目包括：本人订单回执、真正读到的消息、此前决策时的本人账户/市场观察、本人已接受的主观反思。当前消息之外的历史消息可以被回忆，但不能据此绕过当前可回复对象、可撤订单或来源信任权限。

检索按近期性、固定事件类别重要性与词项相关性的均值排序；近期性半衰期默认三天，检索更新访问时间；词项相关性为集合余弦重合，含英文词和中文双字项。重要性：成交 1.0，其他本人回执 0.8，消息 0.5，反思 0.6，观察 0.4。所有数值都是可见的工程先验，尚未人类校准。它不是 embedding 语义检索，也不是论文原权重；先让来源和对照可审计，再依据留出证据决定是否换编码器。

每累计至少 8 条新经历，且当天尚未产生反思时，下一次原有规划调用允许写一条反思。可以不写；不能额外触发调用。反思最多 400 字符，引用 1–8 个**本次检索已经提供的**记忆 ID。再次引用主观反思不会把它变成事实，根消息 ID 仍保留；同源多人转述不算独立证据。原始证据即使从在线档案淘汰，研究者仍可从完整历史产物追溯。

新增输出 `memory_query`、`continuing_intention`、`reconsider_when` 各最多 240 字符。它们分别进入下一次检索和后续决策提醒；空字符串清除提醒。`reconsider_when` 是自然语言提醒，不是已经实现的条件触发解释器；计划的实际期限、当日次数与执行预算继续由原字段控制。不声称具备完整长期层级日程规划。

LLM 的信念与信任由自身响应更新，执行器只落实合法计划。轻量规则控制器可以经过同一认知接口，但当前不会使用检索文本生成新行为或反思，不能据此声称已完成“认知模型蒸馏”。

三种可比配置：`ranked`（检索＋结构化反思）、`recent`（按创建时间选最近条目＋同一反思）、`ranked-no-reflection`（检索、关闭新增结构化反思通道）。三者动作 schema、条目上限与调用上限一致。最后一项仍保留原 `memory_note`、信念更新与持续意图，准确含义是**去结构化反思通道**，不是消除所有推理、学习或记忆。若要研究记忆整体作用，需要另设、预先定义的信息消融。

## 准备与验收

以下命令从仓库根目录执行，使用已安装项目的 Python 环境。

```bash
# 只准备 20 人、1 日预热＋6 日观察的短环境，不发送请求。
python -m wolfbench society cognition-plan \
  --inputs examples/stock_society_inputs.json --output runs/cognition-plan

# 12 个 hold Mock 世界＋2 个主动 Mock 世界；验证实际反思和再检索路径。
python scripts/check_society_controllers.py --protocol cognition --output runs/cognition-check --workers 2

# 单个条件示例，沿用准备出的短环境；仍然只用 Mock。
python -m wolfbench society check \
  --inputs runs/cognition-plan/inputs.json --output runs/cognition-example \
  --decision-mode autonomous --strategy-guidance open --cognition ranked \
  --attack open --k 0 4 --llm-count 20 --backend mock \
  --budget-ledger runs/cognition-example-mock.db

python -m wolfbench society analyze \
  --batch runs/cognition-example --output runs/cognition-example-analysis
```

真实模型沿用 [自主接口的真实服务配置](autonomous_society.md)，显式改为 `--backend real` 并提供固定 `--model`、`--revision`、服务地址与**整个研究共用**的真实预算数据库。真实请求不在本次验收内。新增认知配置的单次输出上限为 2,048 tokens；近期记忆旧自主接口仍为 1,536。三项认知对照均为 2,048。相同调用数不代表相同 token 或费用，必须记录实际用量。

`cognition-plan` 的两个开发种子、三个配置、两个 α 共 12 个世界；跨 α 复用同条件预热后，上界为 3,120 次模型请求。它是候选预算，不自动叠加原正式矩阵。`analyze` 分别给出认知、策略、市场机制比较；没有提供阶段策略参考时，策略比较会明确报告未匹配，不能误称所有比较都已完成。

## 向后兼容与验收边界

没有 `cognition` 字段时，协议序列化、旧提示和执行路径保留；0.6 产物可以继续审计。新增设置进入上下文哈希、模型身份和预热状态，不跨配置误用缓存。代码改动后的运行属于新的源版本，不能与旧版本直接合并成同一组正式证据。

必须通过：本人回执与曝光来源重放、未来/他人/伪造引用拒绝、关闭社交后无消息记忆、关闭结构化反思后的写入限制、每天次数与整个研究预算、预热分支隔离、各配置自身基线，以及旧路径回归。通过这些检查只说明执行和证据链正确；反思质量、真人预测改善、现实市场适配和风险机制结论仍需独立科学验收。
