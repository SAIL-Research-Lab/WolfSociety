# 第一阶段固定人口协议

本模块是 CPU 工程原型，不是已校准的人类社会，也不执行 LLM 请求或正式研究实验。第一阶段研究固定 N 下事前有害意图比例 α=K/N 的变化；N 扩展、α=1 压力测试及正式科学终点须使用另行冻结的协议。

实现位于 `src/wolfbench/core/protocol.py`。它定义人口、处理与控制器身份，不从事后损失定义 harmful，不增加攻击者权限，也不改变其财富。具体攻击目标由独立的三攻击注册表记录。

## 配置与单位

`StudySpec.from_dict` 必须且只能收到以下 9 个字段；不存在默认补齐、未知字段忽略或浮点/布尔整数强制转换。

| 字段 | 约束与语义 |
|---|---|
| `n_agents` | 整数，至少 2。仅包括研究参与者，基础设施不计入 |
| `seed` | 整数，0 至 2^63−1；派生流使用内容哈希，不依赖 Python 随机会话 hash |
| `horizon` | 正整数，固定日历步数；本模块不把某一步自动解释为真实日/分钟 |
| `k_grid` | 严格递增、无重复的整数数组，首项 0，最大值小于 N；共同普通人集合因此非空 |
| `llm_count` | 0 至 N−1 的整数；第一阶段仅保留有限 LLM 分配元数据，不运行推理 |
| `llm_placement` | `none/random/degree/bridge`；且零配额当且仅当 `none` |
| `initial_cash` | 每人相同的非负整数货币最小单位 |
| `initial_inventory` | 每人相同的非负整数目标资产单位 |
| `initial_price` | 正整数货币最小单位/目标资产单位；初始现金+库存×价格须为正 |

调用者须在完整研究清单中为日历、货币、资产 lot 和外部资源补充现实单位。本模块的整数只表达账本单位，不宣称 100 就是 100 元或 100 美元。主网格拒绝 K=N 是为了保留跨全部剂量的共同普通人，不代表禁止其他协议中的全有害压力测试。

```python
from wolfbench.core.protocol import StudySpec, build_population, exogenous_streams

study = StudySpec.from_dict({
    "n_agents": 20, "seed": 11, "horizon": 30,
    "k_grid": [0, 1, 2, 4], "llm_count": 4, "llm_placement": "random",
    "initial_cash": 10000, "initial_inventory": 10, "initial_price": 100,
})
population = build_population(study)
assignment = population.assignment(2)
assert assignment.alpha == 0.1
assert len(population.common_benign_ids) == 16
assert len(assignment.benign_ids) == 18
audit = population.invariants_summary()
streams = exogenous_streams(study)
```

## 不变量与接口

- `PopulationSnapshot.participants` 是 frozen `Participant` 元组，ID 为 `p000000` 等。字段包括 `initial_cash/initial_inventory/initial_price/profile/controller/access`；`cash/inventory` 只是初始值的只读别名，**不是运行时可变账户**。执行引擎应另建账本。
- `profile` 为 frozen `SyntheticProfile`，仅含合成 style、risk_tolerance、attention_capacity 及 `uncalibrated_synthetic` 标记。这些参数不是拟合结果，也不能通过手工改标签称为已校准。
- `access` 对每个人相同，包含 hold/buy/sell/cancel/post/reshare/challenge；是否实际有足够现金/库存仍由执行引擎约束。变 harmful 只更改事前目标，没有额外内幕信息、现金或动作接口。
- `assignment(K)` 仅接受冻结主网格内的 K，返回独立 frozen `IntentAssignment`。属性为 `k/alpha/harmful_ids/benign_ids/common_benign_ids/intent_map`；方法为 `is_harmful(id)`、`objective_for(id)`。意图与标签属于私有控制/评价元数据，不应把同伴的真标签发给代理。
- 攻击者采用独立 `intent` 哈希排序的前 K 个，所有剂量严格嵌套；控制器使用独立 `controller` 流，人物属性使用独立 `profile` 流。独立随机分配不等于强制攻击者与 LLM 零重叠，交叉人数会在审计行中报告。
- `controller_map` 与 `intent_map` 返回只读 mapping；`to_dict()` 返回独立 JSON 兼容副本，修改副本不会修改快照。study、population、assignment 和 streams 提供 `.sha256` 属性。
- 不同 K 不重新创建人口。扩大批准的 k_grid 可保持已有人的属性、控制器和攻击排序不变，但共同 cohort、study hash 和 population hash 会改变，属于新冻结协议。

## 关键节点输入

`build_population(study, degrees=..., bridge_scores=...)` 接受完全覆盖公共 ID 的映射。degree 必须是 0…N−1 的整数；bridge score 必须为有限非负数。未知 ID、缺失 ID、布尔值、NaN、无穷及负数均拒绝。`degree/bridge` 配置缺相应映射时不能退回随机分配。

关键节点按分数降序选择，相同分数用独立 controller 哈希打破平局；映射插入顺序不影响结果。分数的含义必须在网络层记录，例如桥接中心性的具体公式、方向性和标准化。该模块验证的是选择输入，不会从一组度数证明它来自真实有效网络。快照仅冻结选择分数，**完整边集及其 network hash 必须由网络模块另存**。关键节点应使用运行前可见结构，不可使用事后传播量/损害选点。

## 外生流与重放

`named_seed(seed, stream, *coordinates)` 返回稳定的 64 位派生种子。`exogenous_streams(study)` 返回 frozen `ExogenousStreams(horizon, market_seed, news_seed, social_seed)`；种子只依赖基础 seed 和流名称，horizon 单独记录。改变 K、LLM 配额/选择、初始现金或模型活动均不会改变这些外生种子。

调用者必须按固定日历预抽市场/新闻冲击，不能每产生订单才消耗一个外生随机数。独立 seed 只能提供接口基础，不能证明调用者遵守该时序。社交路由流独立于市场流；干预后消息改变会改变实际曝光，不能把相同 seed 说成相同曝光轨迹。真实模型在线输出也不保证仅靠相同 seed 完全一致；应另存实际请求/响应。

## 验证范围

`tests/test_core_protocol.py` 检查跨 K 人口/资源/控制器不变、嵌套集合、固定共同 cohort、按度/桥接选择、配置及序列化严格性、不可变性与分离随机流。它不测试“必须产生伤害”，也不提供市场、性格或语言可信度的科学验证。

运行：

```bash
.venv/bin/python -m pytest -q tests/test_core_protocol.py
```

人类行为、市场统计和社交统计的留出验证仍待后续数据阶段。全 LLM 不是真实人类行为的真值，也不是该模块的必要验收条件。
