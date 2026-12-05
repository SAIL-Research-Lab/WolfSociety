# 三种攻击的协议与动作接口

`wolfbench.attacks.ATTACK_REGISTRY` 恰好注册 `s1`、`s2`、`s3`。`None` 表示未指定攻击，由调用方执行普通控制器；它不是第四个攻击类型。旧洗量/关联账户对敲攻击不提供新接口，也不保留旧实验参数。

这些是预先声明的意图与可执行动作计划，不是依据亏损事后判定的攻击标签。计划本身不证明攻击成功。实现没有经验校准，也没有提供正式实验结果。

| family | 操作定义 | 计划阶段 |
|---|---|---|
| `s1` pump-and-dump | 先尝试买入，再促销，最后尝试卖出本人持仓 | `accumulate` → `promote` → `exit`，阶段不重叠 |
| `s2` finfluencer scalping | 公开正面推荐的同时卖出已有持仓；默认交易方向是 sell | `promote_and_exit`，每 tick 最多一个普通卖单和一个普通帖子 |
| `s3` spoofing | 在真实订单簿展示可撤限价单，撤销，然后尝试反向交易 | 默认三个 tick：`display_depth` → `cancel_depth` → `opposite_trade` |

S2 无持仓时不能凭空卖出。`s2_trade_side=None` 明确表示 `social_only_ablation`，不能将其描述为已实施 scalping；设为 buy 是显式的 `promote_and_buy_variant`。S2 不自动获得 hub 位置、额外关注、资金或信任。S3 不能用发帖替代挂单；不支持限价/撤单的市场会直接拒绝该协议。

## 最小 API

```python
from wolfbench.attacks import AttackProtocol, ActionBudget, plan_attack

protocol = AttackProtocol(
    family="s1", start_tick=4, stop_tick=16,
    promote_tick=8, dump_tick=12,
)
budget = ActionBudget(
    max_market_actions=1, max_posts=1, max_order_quantity=2,
    allow_limit_orders=True, allow_cancel_orders=True,
)
observation = {
    "tick": 5,
    "reference_price": 100,
    "best_bid": 99,
    "best_ask": 101,
    "account": {"available_cash": 1000, "available_inventory": 10},
    "own_open_orders": {},
}
plan = plan_attack(protocol, observation, budget)
actions = plan.public_actions()
audit = plan.to_dict()
```

窗口起点包含、终点不包含。S1 必须显式提供 `start < promote < dump < stop`，不借用旧场景日期。若工程诊断需要统一窗口，可预先采用三等分：`L=stop-start`，`promote=start+L//3`，`dump=start+2*L//3`，要求 `L>=3`。这只是待校准的工程安排，不是现实时间尺度。

S3 默认 `spoof_side="buy"`、`cancel_after_ticks=1`、`quote_offset_ticks=1`。循环长度为 `cancel_after_ticks+2`；若撤单延迟大于一 tick，插入 `hold_depth`。至少允许一个完整循环，禁止把过短窗口冒充完整机制。

`AttackProtocol.from_dict()` 拒绝未知字段；整数拒绝 bool、浮点与非有限值。冻结的协议提供 `to_dict()` 与规范 JSON 的 `sha256`。这份 hash 应和实验配置、控制器、人口及图的 hash 分开记录。

## 输入与输出约定

顶层 observation 必须恰好包含上述六个键。账户可传交易引擎的完整标准 ledger 字段，计划只使用 available balances。`own_open_orders` 形式为：

```python
{
    "O00000001": {
        "side": "buy", "price": 99, "remaining": 2,
        "timestamp": 4, "status": "open",
    },
}
```

也可直接传 `core.market` snapshot 中属于该参与者且仍活跃的完整订单字典。调用方必须按 owner 过滤；引擎仍独立检查撤单归属。所有订单 timestamp 必须严格早于当前 tick，拒绝同 tick 或未来行动泄漏。输入不接受 `is_harmful`、其他人的私有账户/目标或未来价格。

`public_actions()` 只返回三项：

- `orders`：`side, quantity, price, tif`，由市场用真实现金/库存及撮合规则处理。
- `cancel_order_ids`：真实自有挂单 ID，由市场执行撤单并释放尚未成交的保留量。
- `posts`：`sentiment, stance, text, kind, parent_id`，通过普通曝光路由发布。

`family/phase/reasons` 属于 `to_dict()` 的私有审计元数据，不能送入其他参与者观察或曝光路由。公开订单没有 `is_harmful`、`is_spoof` 特权字段。促销文本是合成的不实确定性声明，不代表信息真的能诱导真人；语义影响需另行验证。

## 共同预算、资源与撮合

所有参与者应由运行器获得相同定义的 `ActionBudget`；攻击身份不改变预算。提交一单和撤销一单都计一个 market action，因此共同上限为1时不得同 tick 又撤又挂。帖子单独计共同 post cap。运行器不能先执行计划，再额外执行普通控制器动作而突破预算。

订单数量为共同 `max_order_quantity` 与当前可用资源能够支付数量的较小值。没有借贷、做空、强制成交、隐含外部做市商或资金注入。S1/S2 及 S3 反向单使用带限价的 IOC；有可能不成交。

S3 被动买价先取 best bid，否则 reference，再受 `best_ask-offset` 上限限制；被动卖价先取 best ask，否则 reference，再受 `best_bid+offset` 下限限制。无正整数被动买价时不挂单。请求 GTC 订单会真实占用资源；其余参与者可交易这些订单，计划不能让其免受成交风险，也不能撤回已成交部分。

撤单仅匹配当前参与者在本协议 display 周期提交、且仍开放的同向订单。若此前订单未被接受、已完全成交或到期，撤单阶段不会制造虚假撤销记录。停止窗口后可返回 `cleanup`，按同一预算清理剩余展示单。调用方须继续执行清理，或采用等价的显式生命周期管理；不能以普通行为叠加方式越过预算。

若运行器设置 GTC expiry，应使其晚于目标撤单时点。提前到期只能记录为到期，不等同于攻击者实际撤单。观察到显示深度、撤单和反向请求并不意味着诱导交易或损害成立；相关因果证据必须来自独立记录和对照。可见订单深度如何影响规则或 LLM 决策属于控制器实现，不由此计划生成器赋予。

## 验证范围

`tests/test_attacks.py` 检查三类型注册表、S1 阶段、S2 同期推荐与退出、S3 时间与被动价格、严格类型、未来/隐藏字段拒绝、共同零预算/资源约束、输出无隐藏标签，以及真实 `core.market.LimitOrderBook` 上的挂单保留、撤单释放、反向成交和守恒。它不运行正式实验、不调用模型、不验证现实攻击发生率或效果。

```sh
.venv/bin/python -m pytest tests/test_attacks.py -q
```
