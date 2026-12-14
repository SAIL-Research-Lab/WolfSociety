# 论文实验的代码路径

[运行指南](stock_society.md)中的五个命令共用同一套实验定义。下面的路径相对于 [src/wolfbench](../src/wolfbench/)。

| 步骤 | 代码 | 关键约束 |
|---|---|---|
| 准备输入 | `society/design.py`、`core/observed_network.py` | 从价格表取交易日期，用转发边估计结构统计。保留来源哈希。 |
| 冻结实验 | `society/matrix.py`、`allocation.py`、`topology.py`、`interventions.py` | 固定五等社区、完整 K 网格、普通人群、控制器名单、种子切分及请求上界。开放和阻断共用潜在网络。 |
| 执行世界 | `society/runner.py`、`runtime.py`、`policy.py` | 独立组可并发。组内只预热一次。五条政策轨迹从同一状态出发，额外尾段只计增量成本。 |
| 生成计划 | `society/autonomy.py`、`behaviour.py`、`llm.py`、`llm/backend.py` | 全 LLM 主实验和规则、混合对照共享行动权限。模型失败占额并中止该组。 |
| 执行与测量 | `core/market.py`、`core/social.py`、`society/market.py`、`research_measurement.py` | 逐笔撮合与消息路由分开记录。标准化卖方压力只施加在订单簿克隆上。 |
| 复核与跟踪 | `core/evaluation.py`、`society/validation.py`、`autonomy_validation.py`、`trace.py` | 从原始记录复算账户、消息曝光、个人回执与退出缺口，再做组内差分和跨通道比较。 |

`artifacts.py` 拒绝重复 JSON 键和非有限数值。完整轨迹分块写成带校验和的 `.json.zst`，完整写入后再发布，禁止覆盖。重读只接受当前研究协议。运行器按轨迹释放原始数据，跨世界比较只保留汇总。

`core/data_audit.py` 和 `core/behaviour_audit.py` 可独立核验开发资料。科学资格记录在输入和批报告的 `scientific_gates` 中。工程检查不能替代独立留出验证。
