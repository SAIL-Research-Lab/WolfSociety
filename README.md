# WolfBench

研究局部操纵如何通过信息、决策和共享市场演化为集体损害。

**当前问题：挡住操纵信息，能否挡住集体危机？** 目标是在未见条件下判断，仅保护消息通道是否足够，以及何时还需要保护交易执行。当前是可审计工程框架与待检验设计，尚无支持新主线的确认性实验结论。

## 从这里开始

| 需要了解什么 | 唯一入口 |
|---|---|
| 生成计划、运行实验、复核结果 | [运行指南](docs/stock_society.md) |
| 20、50、100 人的代理分配与决策 | [自主决策](docs/autonomous_society.md) |
| 分阶段请求上限与真实推理准备 | [预算摘要](research/experiment-budget.json)和[GPU 指南](docs/gpu_inference.md) |
| 模块、接口与实际可运行协议 | [技术文档索引](docs/README.md) |

## 目录

```text
research/      实验矩阵生成的分阶段请求预算
src/wolfbench/ 实验矩阵、共享市场与社交网络、模型后端
tests/         单元测试、端到端复核与证据篡改测试
docs/          技术说明及明确标记的工程诊断接口
examples/      日期、网络与行为先验，以及离线身份示例
scripts/       身份分配、性能复测和可选 vLLM 服务
requirements/ 可选 GPU 环境约束
```

本地工作区原始开发资料在 `../data/`，历史工程证据在 `../evidence/`；二者不随 Python 包分发。独立克隆代码仓库时，按技术文档准备资料。个人环境与凭据仍留在本地。

## 开始运行

在本仓库目录使用 Python 3.10+。已有本地环境可将 `python` 换成 `.venv/bin/python`。

```bash
python -m pip install -e '.[dev]'
python -m wolfbench society plan --output runs/plan.json
python -m wolfbench society run --plan runs/plan.json --stage interface --output runs/pilot
python -m wolfbench society analyze --batch runs/pilot --output runs/pilot-audit
python -m pytest -q
```

默认使用 Mock，不访问真实模型。若已有匹配的 `runs/plan.json`，可直接从 run 开始。每次使用新的输出路径。主入口是[运行指南](docs/stock_society.md)，实验阶段与筛选条件由[矩阵代码](src/wolfbench/society/matrix.py)统一生成。

| 散户人数 | 主实验 LLM 人数 | 局部有害人数 K | 外部报价账户 |
|---:|---:|---|---:|
| 20 | 20 | 0、1、2 | 2 |
| 50 | 50 | 0、1、2、4 | 5 |
| 100 | 100 | 0、2、4、8 | 10 |

每种规模五个等大社区。K 人全部来自事先确定的一个社区，其他社区共用同一个订单簿。普通与有害目标使用同一模型和权限，实际行为由每个人自行选择。确认阶段有 96 次独立预热、352 个观察世界。48 个指定父状态各增加四个政策尾段。规则与混合散户单列作对照。

[全阶段预算](research/experiment-budget.json)含接口机动额度为 777,368 次，另加预留共 855,105 次。真实后端需要显式启用；[GPU 指南](docs/gpu_inference.md)说明模型锁定、共享账本和吞吐验收。输入和批报告的 `scientific_gates` 记录四项待验证资格。

## 数据与工程证据

- [开发数据审计](docs/data_audit.md)说明数据来源和使用范围。已有资料不自动成为独立留出集，AAPL 盘口、GME 社交资料和人类行为候选不能拼成同一事件。
- CPU/Mock 性能及来源摘要：[性能与验收](docs/performance.md)。工程通过不代表新机制或真人有效性成立。

新运行写入被忽略的 `runs/`。原始轨迹、失败、配置、源码身份与调用账本一并保留；研究结论必须追溯到实际证据。
