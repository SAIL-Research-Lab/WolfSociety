# 性能、复现与验收边界

版本 0.8.0，2026-12-08。本轮完整规模对照实测 **4.70 倍**，没有达到 100 倍。真实模型由 `society.llm.PlanController → llm.backend.VLLMBackend → /v1/chat/completions` 调用 vLLM 服务；本地或远程地址均可。CPU 验收使用明确标记的 Mock，未运行真实 GPU 模型。

## 同工作量对照

对照冻结修改前的 0.7.0 源码与相同输入，在同一台机器分别运行单工作进程。配置为 200 名散户、20 个外部账户、10 日共享预热＋30 日观察，基准图、seed 101、K=0/40、6 个 Mock LLM 节点、每天上限 2 次，开放策略与完整认知配置。两边均有 831 次 Mock 请求，包括 120 次共享预热；真实请求为零。

| 项目 | 修改前 | 0.8.0 |
| --- | ---: | ---: |
| 仿真＋运行内审计＋完整轨迹写盘 | 452.65 秒 | 96.28 秒 |
| 两世界轨迹压缩体积合计 | 51,872,421 字节 | 78,974,088 字节 |
| 工作进程 | 1 | 1 |
| 模拟天数、人口、请求数 | 相同 | 相同 |

这是各一次未启用 profiler 的端到端测量，不是重复测量的中位数或跨硬件保证。结果规范化与离线再次审计不计入上表；两边计时边界完全一致。压缩文件约大 52.2%，用磁盘空间换取较低的保存耗时。

逐世界比较九类完整证据：成交账本、社交事件、逐日汇总、退出探针、计划与全部观察、执行决策、信任修订、信念观察、最终账户与订单状态。源码身份会改变运行命名空间，因此仅把不作为主体输入的不透明计划 ID 规范化为主体及时间；其余值全部参与哈希比较，全部一致。原始文件仍保留原 ID 与源码清单，未被改写。

## 已清理的重复工作

- 只有实际触发重新规划才构建完整观察，消息接收与触发判断仍逐次执行。
- 记忆检索采用有界词项缓存、ID 索引与 top-k 选择；只复制提供给主体的记录。索引不进入世界状态或模型输入，分支仍独立。
- 订单簿与 JSON 值树使用专用复制，避免通用递归 dataclass 转换；探针仍在独立克隆中执行。
- schema 按内容编译并最多缓存 64 项，每次响应仍严格校验。单个同步请求直接执行，不为它创建线程池；多请求并发有界。未增加模型响应缓存或静默规则回退。
- 独立账本重放从合法初始余额开始，对每笔成交检查两个可能减少的余额，避免扫描所有账户。先透支、后来补回仍立即拒绝。
- 完整轨迹采用确定性 gzip level 1；删除重复控制器验收脚本，统一为 `check_society_controllers.py --protocol autonomy|cognition`。

共享交易原语、三种攻击、拓扑干预、独立审计、请求预算与历史协议回归仍有用途。没有通过删审计、缩短观察期或减少请求来制造加速。

## 复现命令

在仓库根目录安装包后执行，输出目录必须不存在：

```bash
python scripts/benchmark_society.py --output runs/benchmark-full --full
python scripts/benchmark_society.py --output runs/benchmark-profile --profile
python scripts/check_society_controllers.py --protocol autonomy --output runs/autonomy-check --workers 2
python scripts/check_society_controllers.py --protocol cognition --output runs/cognition-check --workers 2
python scripts/check_society_protocol.py --output runs/protocol-check --workers 2
python -m pytest -q
```

第二条是 20 人、1＋6 日的短环境剖析，带 profiler 开销，不能与第一条直接计算加速比。`benchmark.json` 保存实际源码身份、成本与九类输出哈希；切换到冻结旧源码运行相同脚本可复核旧版。CPU 基准始终使用 Mock，不能误发真实推理请求。

完整验收分别重读保存的证据，不用文件存在代替正确性。全套测试中的两个 HTTP 测试需要在本机绑定随机回环端口；它们只验证真实传输代码与超时处理，没有调用真实模型。

## GPU 接手

用 `MODEL=/path/to/model bash scripts/serve_vllm.sh` 启动固定模型；用 [认知协议](cognitive_society.md) 的小规模计划切换 `--backend real`，固定模型 revision，所有实际世界共用同一个 `--budget-ledger`。先跑小规模验收并记录时延、输入/输出 tokens、失败率与 vLLM 实际缓存命中，再确定工作进程数。

启动脚本已默认启用 prefix caching 与 chunked prefill。共同前缀是否命中取决于实际提示与调度；自动前缀缓存加速的是相同前缀的 prefill，不能消除输出解码成本。[vLLM 官方说明](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)

单个世界内后续主体会看到此前成交与消息，因此仍按因果顺序推进；独立世界可有界并行。未测试的 GPU 吞吐、更多硬件或减少 LLM 覆盖不能乘进这次 4.70 倍。市场、社交、人类行为与联合事件的科学验收仍待完成，本轮工程通过不代表正式科学验收通过。
