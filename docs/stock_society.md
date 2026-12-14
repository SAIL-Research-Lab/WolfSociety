# 股票社群实验运行指南

在仓库根执行。研究目标和人数见[项目概览](../README.md)，分阶段请求上限见[预算摘要](../research/experiment-budget.json)。所有下列示例均为本机 Mock，默认不访问模型。使用新路径，输出文件和批目录按独占方式创建。

## 生成并核对计划

若已有匹配的 `runs/plan.json`，直接从第二条命令开始。运行前会重建计划并检查其一致性。

```bash
python -m wolfbench society plan --output runs/plan.json
python -m wolfbench society run --plan runs/plan.json --stage interface --output runs/pilot
python -m wolfbench society analyze --batch runs/pilot --output runs/pilot-audit
```

- [matrix.py](../src/wolfbench/society/matrix.py) 是矩阵生成入口，预算摘要由同一函数生成并随测试校验。默认[输入](../examples/stock_society_inputs.json)提供 31 个实测日期、开发用转发图统计和行为先验。需要重建来源时用 `society prepare --prices 日线.csv --edges 边表.csv --output 新目录`，运行时传入 `--inputs 新目录/inputs.json --plan 新目录/campaign.json`。
- 计划文件中的 `groups` 定义每次预热和后续轨迹。`rosters` 用名单哈希索引，含个人 ID、所属社区、有害目标顺序、控制器和各 K 的实际人数。运行前重建整张矩阵再对比文件，任意更改会拒绝运行。第一阶段接口测试只取一个剂量，不估计处理效应。
- 真实推理必须显式指定后端、模型及 revision，详见 [GPU 与预算](gpu_inference.md)。服务器身份仍须对照模型清单核实。账本统一为仓库内的 `runs/campaign-real-requests.db`。不要清空 runs。Mock 有独立账本。

## 选取任务

| `--stage` | 组数 | 观察世界 | 目的 |
|---|---:|---:|---|
| `interface` | 1 | 1 | 20 人，K=1，开放，κ=1，最多 280 次，另留 120 次压测 |
| `development` | 96 | 192 | 20、50 人，四种覆盖率的配对诊断 |
| `confirmatory_scale_and_dose` | 96 | 352 | 20、50、100 人，全 LLM，含预设的 48 个政策父状态 |
| 随上一项执行的政策分支 | 共用父状态 | 额外 192 个尾段 | 每个父状态新增四个尾段，继续组不重复执行 |
| `mixed_controller_sensitivity` | 96 | 384 | 50 人，0、10、25 名 LLM |
| `long_horizon_validation` | 32 | 64 | 20、100 人，延长到 30 个观察日 |
| `second_model` | 16 | 64 | 50 人，更换模型，两个意图组一起替换 |
| `planning_frequency_four` | 16 | 64 | 50 人，每人每天至多四次计划 |

按 `--retail`、`--seed`、`--route`、`--capacity`、`--llm-count` 取交集。每组始终包含规定的所有 K，避免漏掉配对基线或把预热重复计费。没有单独的政策重跑入口。以下示例检验一个种子的路由对照，覆盖 6 个观察世界和 4 个政策尾段。

```bash
python -m wolfbench society run --plan runs/plan.json \
  --stage confirmatory_scale_and_dose --retail 20 --seed 5001 \
  --capacity 1 --workers 2 --output runs/channel
python -m wolfbench society analyze --batch runs/channel --output runs/channel-audit
```

研究组中 K 只改变目标名单的前缀。开放与阻断条件分别预热，后者从预热起阻断所有双向跨群消息，所有人仍共享市场。相同 K 的开放与阻断效应按各自无攻击基线作差。预测分割保存在 `group.split`，按种子计重复。控制器敏感性、第二模型与频率对照须使用主阶段同条件的参考组，不能把输出条数当独立重复。

## 运行与审计

- Mock 使用进程池，真实推理使用独立组的有界线程并发。组内持续复用连接，保持观察、计划、执行和成交的时序。默认 4 个 worker，Mock 最多 16，真实最多 96，实际不超过所选独立组数。单个组只有一个在途决策。启动时长任务优先，首个失败后停止投递新组，已在途组收尾。重试前读取报告，按失败或未启动的组筛选到新目录，仍用原总账。
- `check_plan.json`、`inputs.json`、源码清单和环境清单记录本批身份。`report.json` 给出组状态、未启动组数、墙钟时间、成功批次的逻辑调用总数和有效吞吐。`group_report.json` 及 `requests.jsonl` 记录每组成本、逐请求内容、响应和用量。失败也在发送前占额。
- `k*.json.zst` 是完整轨迹，包含原始账户、订单、成交、计划与社会消息。分析阶段重新核验条件、哈希、请求与计划对应、成本、所有分支和前缀。输出 `analysis.json` 中的 `paired` 是各 K 减自身对照，`mechanism_comparisons` 是跨通道差分，`policy_branches` 是带共同检查点、成本与自身基线的五条政策轨迹。缺失参照显式列为 unmatched。
- 观察第 3 日结束分叉。停止发布只拦截分配了有害目标者的新增帖子，旧帖、记忆和交易继续存在。纠正公开检查点的模拟基本面，属于有真值的理想化干预。有限支持动用背景账户分叉时可用现金的至多 10%，逐日开盘限量买入，不增发资金。每个结果的 `cost` 记录完整观察路径，组汇总仅累加一次预热与所有 `incremental_cost`。
- 退出探针在观察日 4、6 及长窗口日 30 的独立市场克隆上执行。按种子事先抽取来源社区外的四分之一卖方，即 4、10、20 人。仅释放其自身挂单，按实际持仓每人最多测 40 股，卖价下限为收盘价的 98% 向上取整，6 轮、每轮 60 模拟秒。保留届时仍合法的其他买单，仅允许有限外部账户新增买单。观察实际波动率、报价撤销和 0.12 阈值停报，区分缺仓和未成交，零有效需求记为缺失。上述参数是开发设定，需做正常市场和敏感性检查。
- 工程验收不授予科学资格。Mock 只检验机械路径，不能估计人类反应、政策有效性或 GPU 工期。当前只接受论文矩阵生成的、绑定冻结计划的批次。
