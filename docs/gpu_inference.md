# GPU 推理与请求账本

本轮仅完成 CPU 工程验证；没有启动 GPU、加载真实模型或测得实际吞吐。百人社会中同一世界的决策依赖当前状态，必须保持因果串行；用独立实验组的线程并发给一个 vLLM 服务供给请求。`MAX_NUM_SEQS` 和客户端并发都是服务参数，不是社会人口。

## 连接与内存

`VLLMBackend` 持有有界 HTTP keep-alive 池，上限为其 `concurrency`。每个 socket 同时只供一个请求使用；完整读取响应后才回池，网络异常、截断响应及 HTTP 错误会关闭连接。失效连接不会在传输层隐式重发。正式 `PlanController` 仍要求 `retries=0`；拒答、输出截断、schema 错误均拒绝世界，不采样到满意为止。

每个 worker 内创建 backend/账本，结束时分别 `close()`；不在父进程创建后通过 fork 共享连接。长运行设置 `retain_audit_rows=False`，将逐请求审计持续写文件；这不缓存模型答案，也不更改计划、输入时序或模型参数。keep-alive 节省握手，不能替代真实 GPU 吞吐测量。

## 同一总账与兼容规则

```python
from pathlib import Path
from wolfbench.society.llm import RequestBudget, RESEARCH_REQUEST_LIMIT

# 必须指向已有研究总账；下面路径从仓库根解析。
with RequestBudget(Path("runs/campaign-real-requests.db"),
                   kind="real", limit=RESEARCH_REQUEST_LIMIT) as budget:
    print(budget.used, budget.ceiling)
```

- 旧 `RequestBudget(path, ceiling=40000, kind="real")` 兼容，`ceiling` 最大仍是 40,000。
- 新 `limit` 必须显式给出，最大 `RESEARCH_REQUEST_LIMIT=855105`。传 `limit=855105` 可在原账本原子提额，保留既有请求和已用额度，并记入 `budget_changes`。不自动减额或清空；用旧默认打开已提额账本会拒绝配置混用。兼容指新版代码继续读取旧账并保留旧协议；迁移后不承诺旧版程序二进制可直接运行新表结构。
- SQLite 采用持久连接、WAL 和 `synchronous=FULL`。发送前事务提交占额；失败、崩溃和重跑不退额。旧账迁移一次计数，之后计数器与请求插入在同一事务内更新；重复 ID 整批回滚。旧客户端的请求 INSERT 也由数据库触发器记账。
- 同机各进程各开一条连接、共享同一路径。WAL 账本放本机可靠磁盘，不放多机共享网络文件系统。不要在运行时移动/删除账本或其 WAL；复制备份应使用 SQLite backup API 或全部关闭后备份。
- 路径约束属于研究运行器：不能为每组、压测或失败重跑更换账本。通用库没有能力发现另一个目录中用户自行创建的所有数据库；不声称它提供跨任意路径的全局防篡改保护。Mock 必须单独使用 `kind="mock"`。

## vLLM 参数与小试

[scripts/serve_vllm.sh](../scripts/serve_vllm.sh)继续固定服务端生成配置、支持 prefix caching、chunked prefill、结构化输出、TP/DP 与可选版本清单；新增 `MAX_NUM_BATCHED_TOKENS` 显式调度参数，不替用户选择未经测量的“最佳值”。官方说明中，token 批量、并发序列和 KV cache 容量共同影响延迟与吞吐，不能只调人口标签。[vLLM 优化说明](https://docs.vllm.ai/en/stable/configuration/optimization/)

模型能完整放入单卡时可先 TP=1；需要分片再提高 TP，有额外显存/卡且足够独立请求时再测 DP。保持提示、max_tokens、精度、模型/tokenizer revision 与采样参数不变，对比 1/2/4/8 个独立组的整批有效请求/秒、延迟和失败率；这些是候选测试点，不是已验收配置。更换量化、降低输出上限或禁用模型思考会改变实验条件，应单独验证，不能称纯工程加速。

服务端 `VLLM_BATCH_INVARIANT=1` 仍须核验当前模型、硬件和版本支持，并用相同请求的不同并发次序比较输出；仅固定 seed 不保证跨批次调度等价。[vLLM batch invariance](https://docs.vllm.ai/en/stable/features/batch_invariance/)

接口小试通过后，使用[并发压测脚本](../scripts/tune_vllm.py)在相同模型和端点上重放 30 条不同长度、涵盖两种目标的请求。并发取 1、2、4、8，最多额外 120 次，和接口世界最多 280 次合计不超过阶段 0 的 400 次。该命令会消耗真实推理预算。

```bash
python scripts/tune_vllm.py --batch runs/interface-real-first --output runs/gpu-sweep --monitor-local-gpu
```

远端服务须显式传与小试相同的 `--base-url`，在服务端采样。输出 `sweep.json` 含每次吞吐、延迟和模型决策哈希。只在四档决策完全相同时给出吞吐最高的候选并发度。若本机具备 nvidia-smi 且已选择监测，则各档记录 `gpu.csv`，可检查利用率、显存和功耗。固定顺序和重复提示会受缓存预热影响，候选值须在开发阶段的不同社会组复核。脚本不会自动推进其他阶段。

另有 `scripts/benchmark_vllm.sh` 做指定数量的单点复测。每次都单独消耗额度，不与上述 120 次重复安排。

研究脚本固定账本为仓库的 `runs/campaign-real-requests.db`，拒绝其他路径覆盖，与从仓库根运行的 `society run` 一致。若历史总账在别处，须先显式核对并迁移原账（包含已用额度），不能直接新建以绕过历史支出。`REQUEST_LIMIT` 默认仍为 40000，上面显式值才会提额。压测请求 ID 带输出目录身份，避免不同压测互相碰撞；预占成功的重复 ID 不会再发。

直接 `python -m wolfbench.llm.backend` 为保留通用独立工具兼容性，可省略 `--budget-ledger`，报告中 `budget=null`；**此路径不属于研究执行入口**。研究使用脚本或显式 `--budget-ledger ... --request-limit ... --retries 0`。

正式运行入口已经是 `society run`。例如从仓库根生成计划后运行接口小试（以下只是命令说明，本轮没有执行真实小试）：

```bash
python -m wolfbench society plan --output runs/study-plan.json
python -m wolfbench society run --plan runs/study-plan.json \
  --stage interface --backend real --model served-model \
  --revision immutable-weight-revision --request-limit 855105 \
  --workers 1 --output runs/interface-real-first
```

生成计划与运行必须使用相同 `--inputs`；如更换输入，两条命令都显式传入。接口小试之后才按冻结计划选择后续阶段。

## GPU 监测与判定

在 GPU 主机另开终端，先创建全新证据目录，再运行以下只读采样；结束时 Ctrl-C：

```bash
nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw --format=csv -l 1
```

保留输出及启动清单、驱动/CUDA/vLLM版本。通过服务端 `/metrics` 观察排队请求、运行请求、KV cache使用率、抢占次数、请求延迟与 token吞吐，并与客户端实际成功请求/秒一起看。GPU低利用率可能是供给不足或CPU准备耗时；高KV占用/抢占和持续排队则需调整并发、token批量或容量。指标名称随锁定版本核验，不以单张GPU截图证明吞吐。[vLLM production metrics](https://docs.vllm.ai/en/stable/usage/metrics/)

验收至少包括：同组因果顺序不变、不同并发度输出一致性、完整结构化输出和token usage、零静默回退、失败仍占额、实际账本用量与请求审计核对、峰值RSS/显存、有效请求/秒及尾延迟。CPU回环测试不代表真实GPU验收。

## 本轮 CPU 检查记录

`tests/test_inference_resources.py` 与 `tests/test_vllm_backend.py` 共 74 项通过，包含本机 HTTP 回环（无模型）、4 进程同账竞争、进程占额后强制退出、旧账迁移/显式提额、重复 ID 回滚及失败占额。20 个串行不同种子请求只建立 1 条 TCP 连接，输出逐条独立；持久审计模式的内存审计列表保持为空。请求路径 SQL trace 没有逐请求 `COUNT(*)`。并行批次复用不超过 3 条连接；研究脚本拒绝环境变量和 CLI 更换账本。shell 语法与帮助命令、ruff 与 diff 空白检查通过。

同机 SQLite 微测：各轮新建 Mock 账本，预填 20,000 项，再计时 1,000 次单项 `reserve`＋`used`，三轮结果如下；这是账本开销，不是 GPU 或整批社会模拟加速比。

| 实现 | 三轮秒数 | 中位数 |
|---|---|---|
| 旧连接/全表计数 | 0.76310 / 0.77480 / 0.94633 | 0.77480 s |
| 新持久连接/事务计数 | 0.07847 / 0.08303 / 0.13691 | 0.08303 s |

中位耗时约缩短至 1/9.33。旧实现取自本轮保留的源码快照，其 `society/llm.py` SHA256 为 `b6ec0e52a42076f6957eac77eb06d30a12858ce032f6ce3ab3b4d9f83d373ad2`；两侧均保留 FULL 同步，测量无模型请求。
