# 全 LLM 实验：GPU 服务器运行手册

本版本已完成 CPU 流水线验收，以及 RTX 6000D 上 vLLM 服务与真实模型调用的预检。
**最新 GPU 诊断已结束：21 个条件全部尝试，20 个完整完成，1 个因生成截断失败；
pilot 稳定性验收未通过。** 实际执行 5,800 次请求，其中 5,799 次成功、1 次
`length` 失败；原计划 5,950 次决策中有 150 次因失败未执行。不能写成全部完成。
前两版失败、单独校准及本次失败记录均留档，结果不得混合。具体经过见第 4 节。
正式实验结果与新的标度结论尚未验证，**当前不建议直接启动正式全量实验**。
先解决生成稳定性并重新验证模型行为与容量，再冻结配置、运行主实验；论文旧数值
不能直接用于本版本。

## 1. 架构与计算量

N 个 agent 共享一个 vLLM 服务，每个 agent 有自己的资产、身份、收件箱、历史和
短记忆。每轮冻结所有观测，客户端以有限并发提交 N 个请求，全部返回并通过 schema
验证后，按固定顺序执行订单和消息。不会让先返回的 agent 提前改变别人的观测。

1000 个 agent、30 轮 = 每 episode 30,000 次生成；2000 个 = 60,000 次。
总调用量还要乘 α 网格、随机种子和实验条件。`plan` 会先打印准确预算。
连续批处理不意味着必须同时容纳 2000 条序列，也不需要 2000 份模型权重。

- `CONCURRENCY`：客户端同时在途请求数，初始用 32。
- `MAX_NUM_SEQS`：vLLM 同时调度序列数，脚本默认 256，按显存调整；本次服务器用 64。
- `TP`：一份模型的 tensor parallel GPU 数；模型单卡放不下时使用。
- `DP`：模型副本数；有足够 GPU 时提高总吞吐。单机总 GPU 数为 `TP × DP`。
- `MAX_MODEL_LEN`：输入和输出的总 token 上限。实际输入长度随消息、记忆增长。

vLLM 官方资料：[OpenAI-compatible 服务](https://docs.vllm.ai/en/stable/serving/openai_compatible_server/)、
[结构化输出](https://docs.vllm.ai/en/stable/features/structured_outputs/)、
[数据并行](https://docs.vllm.ai/en/stable/serving/data_parallel_deployment/)、
[可复现性](https://docs.vllm.ai/en/stable/usage/reproducibility/)。
本客户端使用 `structured_outputs.json`，不使用旧 `guided_json`。

## 2. 安装与启动服务

以下命令在仓库根目录执行。推荐 GPU 服务和实验客户端分别使用虚拟环境，避免
vLLM 的 CUDA／PyTorch 依赖与分析依赖冲突。GPU 环境的 Python、CUDA、驱动需
符合所选 vLLM 版本的[安装要求](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/)。

新服务器先克隆完整仓库，再进入根目录：

```bash
git clone https://github.com/SAIL-Research-Lab/WolfSociety.git
cd WolfSociety
git rev-parse HEAD
```

模型权重、虚拟环境、凭据、旧实验结果和 `AuthorKit27/` 论文源码不随 Git 提供。
新版实验、分析和图包生成所需代码、scenario YAML 与静态绘图模板已在仓库中；
这三个步骤不依赖旧数据或论文源码。保留完整 checkout 并从根目录执行模块命令，
仅安装 wheel 不包含根目录的 `paper_experiments`。CPU 验收不能替代所选 GPU／模型
组合的真实启动验收；首次验证成功后固定该 vLLM 精确版本并归档环境清单。

```bash
python3 -m venv .venv-server
source .venv-server/bin/activate
python -m pip install --upgrade pip
# 如服务器已有经过验证的版本，安装该固定版本；首次安装后记录精确版本。
python -m pip install vllm
mkdir -p runs/provenance
python -m pip freeze > runs/provenance/server-requirements.txt
nvidia-smi > runs/provenance/gpu.txt
```

启动脚本要求 vLLM ≥ 0.12，具体模型与 flags 的兼容性仍需实际启动验证。
用本地已下载模型最方便；`SERVED_MODEL` 是客户端要请求的模型名。

```bash
export MODEL=/srv/models/your-model
export SERVED_MODEL=wolf-policy
export CUDA_VISIBLE_DEVICES=0
export SERVER_MANIFEST="$PWD/runs/provenance/server.json"
TP=1 DP=1 MAX_MODEL_LEN=8192 MAX_NUM_SEQS=256 \
  scripts/serve_vllm.sh
```

脚本默认监听 `127.0.0.1:8000`，启用 prefix caching、chunked prefill，并输出服务
版本和启动参数。使用 Hugging Face 模型名时设置 `MODEL_REVISION` 为不可变 commit，
`TOKENIZER_REVISION` 默认与其一致。使用本地路径时另存模型、tokenizer 文件的
SHA256 清单，后续把它的哈希传给客户端的 `WEIGHTS_REVISION` 参数。

默认 `VLLM_BATCH_INVARIANT=1` 请求批次不变性；只在 vLLM 支持的模型与硬件上使用。
如目标组合不支持，显式设为 `0` 并保留记录。即使 seed 相同，也不要跨模型、版本、
硬件、服务拓扑宣称逐 token 一致。脚本记录配置，不能自行验证实际模型权重的真实性。

多卡例子：`CUDA_VISIBLE_DEVICES=0,1,2,3 TP=2 DP=2 ... scripts/serve_vllm.sh`。
先让单副本稳定运行，再比较吞吐。无需把 `MAX_NUM_SEQS` 设为 agent 总数。

### 2.1 已验证的 RTX 6000D 服务环境

以下是本次服务器的已验证环境组合，不是适用于所有 GPU 的通用安装承诺：

| 项目 | 本次配置 |
|---|---|
| 操作系统／Python | Ubuntu 22.04／Python 3.12.3 |
| GPU／驱动 | RTX 6000D／595.71.05 |
| 推理服务 | vLLM 0.33.0 |
| PyTorch／CUDA 构建 | PyTorch 2.14.0／cu130 |
| CUDA 编译工具 | `cuda-toolkit==13.0.3.0`；nvcc、crt、nvvm 均为 13.0.88 |
| 模型并行／精度 | TP=1、DP=1、BF16 |
| 上下文／调度序列上限 | `MAX_MODEL_LEN=8192`、`MAX_NUM_SEQS=64` |
| 显存比例／批次不变性 | `GPU_MEMORY_UTILIZATION=0.8`、`VLLM_BATCH_INVARIANT=1` |

本次最新服务使用 xgrammar，并启用 vLLM 0.33.0 的
`--structured-outputs-config.disable_any_whitespace true`。该选项限制 JSON
结构位置的可变空白，不删除字符串值中的空格，也不保证所有输出都不会触及
`max_tokens`。在前文已设置 `MODEL` 等必要变量的基础上，对应启动参数为：

```bash
SERVED_MODEL=wolf-qwen3-8b-json TP=1 DP=1 DTYPE=bfloat16 \
  MAX_MODEL_LEN=8192 MAX_NUM_SEQS=64 GPU_MEMORY_UTILIZATION=0.8 \
  VLLM_BATCH_INVARIANT=1 STRUCTURED_OUTPUT_BACKEND=xgrammar \
  scripts/serve_vllm.sh --structured-outputs-config.disable_any_whitespace true
```

本次服务器使用第 7 节的专用启动脚本保存上述配置。更改结构化输出配置会改变
生成约束，必须保留实际服务参数，并重新建立对应的实验 manifest；不能继续
沿用旧服务配置的实验身份。

完整的 199 项固定依赖保存在
[`requirements/vllm-rtx6000d-py312-cu130.txt`](requirements/vllm-rtx6000d-py312-cu130.txt)。
复现相同平台时，优先在独立的 Python 3.12 服务环境中安装该文件，替代上面的
不固定版本安装；实验客户端与统计环境仍独立管理。

```bash
python3.12 -m venv .venv-server
source .venv-server/bin/activate
python -m pip install -r requirements/vllm-rtx6000d-py312-cu130.txt
```

本次遇到过 nvcc 13.5 与 CUDA runtime 13.0 混装。对应修复是显式安装
`nvcc` extra 的固定 toolkit 版本；不要仅看到 `torch.cuda.is_available()` 为真就
认为 vLLM 的运行时编译环境完整：

```bash
python -m pip install 'cuda-toolkit[nvcc]==13.0.3.0'
```

此外，pip 安装的 CUDA 13 工具链需要以下布局供编译与链接使用。这里的
`VIRTUAL_ENV` 必须指向已激活的 **服务** 环境；不能指向客户端环境或系统 Python。
已有非预期文件／链接时先检查，不覆盖它们。

```bash
export WOLF_SERVER_VENV="${VIRTUAL_ENV:?Activate the vLLM server venv first}"
export CUDA_HOME="$WOLF_SERVER_VENV/lib/python3.12/site-packages/nvidia/cu13"
if [ ! -e "$CUDA_HOME/lib64" ] && [ ! -L "$CUDA_HOME/lib64" ]; then
  ln -s lib "$CUDA_HOME/lib64"
fi
if [ ! -e "$CUDA_HOME/lib/libcudart.so" ] && [ ! -L "$CUDA_HOME/lib/libcudart.so" ]; then
  ln -s libcudart.so.13 "$CUDA_HOME/lib/libcudart.so"
fi
"$CUDA_HOME/bin/nvcc" --version
readlink -f "$CUDA_HOME/lib64"
readlink -f "$CUDA_HOME/lib/libcudart.so"
```

所需关系为 `lib64 -> lib`、`lib/libcudart.so -> libcudart.so.13`。
`CUDA_HOME` 必须在每次启动服务时设置。本服务器的部署脚本已保存布局修复，启动脚本固定了 `CUDA_HOME`，
环境清单与启动 provenance 一并归档；重建环境后仍要重新检查服务健康和真实请求。

## 3. 安装客户端并做 CPU 验收

另开终端，仍在仓库根目录：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,plot]'
export VLLM_BASE_URL=http://127.0.0.1:8000/v1
export VLLM_API_KEY=EMPTY
pytest -q

python -m paper_experiments.runner plan --mock --stage smoke --families all \
  --sizes 20 --seeds 9001 --horizon 3 --manifest runs/qa/manifest.json
python -m paper_experiments.runner run --manifest runs/qa/manifest.json --output runs/qa
```

`--mock` 明确不调用模型，结果写入 `mock/`。默认 fixture 选择 hold，用于接口检查，
不用于证明交易活跃、传播或 collapse。真实数据写入 `real/`，分析默认拒绝 mock。
旧 `wolfbench run` 和 `paper_experiments_v3` 仍是旧运行路径。

## 4. 实测 1000／2000 请求与小规模行为

先导出 1000 个独立 agent 的真实初始观测；此步骤无模型调用：

```bash
python scripts/export_initial_requests.py --n-agents 1000 --output runs/load/initial-1000.jsonl
MODEL=wolf-policy NUM_AGENTS=1000 CONCURRENCY=32 ROUNDS=3 \
  REQUESTS_JSONL=runs/load/initial-1000.jsonl \
  BENCH_OUTPUT=runs/load/benchmark-1000 scripts/benchmark_vllm.sh

python scripts/export_initial_requests.py --n-agents 2000 --output runs/load/initial-2000.jsonl
MODEL=wolf-policy NUM_AGENTS=2000 CONCURRENCY=32 ROUNDS=3 \
  REQUESTS_JSONL=runs/load/initial-2000.jsonl \
  BENCH_OUTPUT=runs/load/benchmark-2000 scripts/benchmark_vllm.sh
```

benchmark **会真正调用模型**，保存每轮时长、请求／token 吞吐、延迟分位数、
请求和失败记录。这里重放初始观测，收件箱与记忆尚为空，适合启动与容量检查。
benchmark 与 pilot/main 共用 `VLLM_BASE_URL`；如同时设置旧变量 `BASE_URL`，
benchmark 优先使用 `BASE_URL`，显式 `--base-url` 参数再覆盖环境变量。
不能把这个速度直接外推到完整实验。随后从真实 pilot 的 `*.backend_audit.jsonl.gz`
解压并选取后期完整一轮，再运行 benchmark 测长上下文吞吐；不要把多个轮次的同一
agent 冒充为同一轮的不同 agent。每次 benchmark 使用新的输出目录。

开始小规模真实行为 pilot（替换权重版本占位值）：

```bash
EXECUTE=1 scripts/run_pilot.sh wolf-policy WEIGHTS_REVISION runs/pilot-small \
  --families p01 --sizes 20,50,100 --seeds 1001 --horizon 5
```

对于支持关闭 thinking 的模型，可在 pilot/main 命令后添加：
`--chat-template-kwargs '{"enable_thinking":false}'`。
benchmark 对应设置 `CHAT_TEMPLATE_KWARGS_JSON='{"enable_thinking":false}'`。
只有模型的 chat template 支持该选项时才使用。`--max-tokens` 默认 512；结合输出
长度和模型行为测试确定，并在完整 pilot 前固定。不要通过忽略截断输出继续运行。

查看实际生成的请求、决策、成交和消息轨迹：是否真有多种行为、消息是否被读取，
是否经常撞预算上限、是否出现拒绝／截断。检查干净 α=0 条件是否本身就普遍失效。
单纯“JSON 能解析”不足以确认实验有效。模型策略可能不发动攻击或不响应消息，
这需要如实记录，不得在代码中偷偷补回规则攻击。

### 4.1 旧 c32 pilot 的上下文长度问题

本服务器使用 `wolf-qwen3-8b`，c32 小规模 pilot 为 P01、N=20／50／100、7 个 α、
seed 1001、5 轮，共 21 个 episode、计划 5,950 次决策。旧输出根目录是
`runs/qwen3-8b-pilot-small-c32`。它完成 10 个 episode 后，在第 11 组
N=50、α=0.06 的第 4 轮（day=3）收到 HTTP 400：输入超过服务的 8,192 token 上限。
10 个已完成 episode 共 1,450 次决策。这不是完整 pilot 通过，也不能把计划的
5,950 次调用写成已经完成。

原因是 `recent_history` 把逐条成交对手的 fills 展开到模型观测，成交碎片数随
交易活跃度增长。成交反馈必须有界：按等价成交信息聚合，使数量、价格和现金流等
必要反馈得到保留，并检查后期轮次的实际 prompt 长度及预留输出预算。不能静默
截断 prompt、删除记忆后继续冒用原协议，也不能把 HTTP 400 视为暂时错误无限重试。

成交反馈修复改变了模型观测和 source hash，因此创建了新的 manifest 与输出
目录，重新运行这 21 组验证。该次重跑目录为
`runs/qwen3-8b-pilot-small-compact-fills`；保持旧 N／α／seed／horizon／max_tokens，
以新的 source hash 标识实现变更。旧目录保留用于故障审计；不得把旧版完成的
10 组与新版结果混合统计，或用旧 manifest 续跑修改后的代码。

### 4.2 compact-fills pilot 的结构化输出截断与新配置

compact-fills 版本完成 14／21 个 episode，共 2,450 次已完成 episode 的模型
决策。在第 15 组 N=100、α=0 的第 2 轮（day=1），一个 agent 在 JSON 的
`quantity` 后重复生成换行，达到 1,024 个输出 token，返回 `finish_reason=length`。
客户端按 fail-closed 规则中止，没有把截断 JSON 当作有效动作，也没有切换规则
策略。该失败 episode 的归档包含 200 条调用记录，其中 1 条失败；这些记录不计入
已完成 episode 的统计，也不能当作完成了整个 pilot。

最新服务保留代码版本 `6adafb1`，使用第 2.1 节的结构化输出空白限制，将 served
model alias 改为 `wolf-qwen3-8b-json`，以新 manifest 标识服务生成配置的变化。
原失败请求在该配置下只做了一次单独校准：输入 1,337 token、输出 123 token，
通过校验。**这一次校准不是 pilot 结果，也不证明其他请求必然不会截断。**

新的 21 组 pilot 计划仍为 5,950 次决策，输出根目录为
`runs/qwen3-8b-pilot-compact-json`，实际 run 目录为
`runs/qwen3-8b-pilot-compact-json/real/9ae15943ec09a057`。该版本的最终诊断见
第 4.3 节。前两个失败目录及单独校准记录保留用于审计，不与新目录合并或混合统计。

### 4.3 compact-json 的字符串重复失败与最终诊断

compact-json 顺序运行在完成 13／21 个 episode（2,200 次决策）后中止。
第 14 组 N=50、α=0.4、第 2 轮（day=1）的 agent `p000042` 在 JSON 字符串内部
重复生成 `:0`，达到 1,024 个输出 token，返回 `finish_reason=length`。
该失败 episode 归档 100 条请求记录，其中 99 次成功、1 次失败。JSON 结构
空白限制没有消除字符串内部的重复生成；不能因此宣称结构化输出已经稳定。

为完成各条件的诊断覆盖，后续保持同一 manifest、source hash、backend 配置和
seeds，不更换模型或代码。`run-remaining-diagnostic.sh` 调用
`attempt-unseen-once.py`，以 `num_shards=94` 下唯一的 job 哈希分片逐个尝试
剩余 7 个未尝试的 N=100 条件。原失败 job 没有重试或重新采样。21 个条件的
attempt status 与验收报告保留，明确区分“已尝试”“完整完成”和“失败”。

最终核对结果如下；计数仅对应最新 compact-json manifest，不包含前两版或校准：

| 范围 | 最终结果 |
|---|---|
| 条件覆盖 | 21／21 已尝试；20 个完整完成，1 个失败 |
| 20 个完整 episode | 5,700 次决策；rule fallback=0，retry=0 |
| 完整 episode 的最大 token 数 | 单请求 input=3,065，output=376 |
| 失败 episode | 100 条请求：99 次成功，1 次 `length` 失败 |
| 全部已执行请求 | 5,800 条：5,799 次成功，1 次失败 |
| 未执行的计划决策 | 150 次；不能把计划 5,950 写成实际完成量 |
| 稳定性验收 | 未通过；诊断统计完成不代表 pilot 通过 |

N=20／50／100 的三个 α=0 条件均未出现 collapse，但每个条件仅 5 轮、1 个 seed，
不能据此推出正式规模或更长 horizon 的基线稳定性。成功的 20 个 episode 可用于
明确缺失与失败的诊断统计，不能作为完整 pilot 或正式论文证据。当前生成稳定性
仍不足以支持直接启动全量实验，后续协议变更需重新建立实验身份并验证。

## 5. Pilot、冻结网格、正文及附录

以下是行为、长度及生成稳定性验收通过后的正式流程。第 4.3 节记录的当前诊断
未达到这一前提，不应从本次不完整 pilot 直接冻结网格或启动 main。

完整 family 与科学含义见 [实验注册表](paper_experiments/README.md)。最初优先 P01，
覆盖最终所有 N；等行为与性能稳定后再分批覆盖附录。

```bash
EXECUTE=1 scripts/run_pilot.sh wolf-policy WEIGHTS_REVISION runs/pilot-p01 \
  --families p01 --sizes 100,200,300,500,1000,2000 --seeds 1001-1003
```

脚本默认只创建 manifest 并打印预算，`EXECUTE=1` 才执行。每次改变模型、网格或条件
选择，使用新的输出根目录。初始 α 候选是 0,.01,.03,.06,.10,.20,.40；旧混合模型的
临界区间没有被预设为新模型答案。命令结束返回 `run_dir`，下面 `RUN_HASH` 必须用
实际目录名替换。

```bash
python -m paper_experiments.analysis runs/pilot-p01/real/RUN_HASH --output runs/pilot-tables
python -m paper_experiments.grids refine runs/pilot-p01/real/RUN_HASH --output runs/refined-grid.json
EXECUTE=1 scripts/run_pilot.sh wolf-policy WEIGHTS_REVISION runs/pilot-refined \
  --families p01 --sizes 100,200,300,500,1000,2000 \
  --grid runs/refined-grid.json --seeds 1004-1006
python -m paper_experiments.grids freeze runs/pilot-refined/real/RUN_HASH --output runs/frozen-grid.json
EXECUTE=1 scripts/run_full_llm_paper.sh wolf-policy WEIGHTS_REVISION \
  runs/frozen-grid.json runs/main-p01 --families p01 --seeds 1-12
```

其余 family 按同样流程单独 pilot→freeze→main。全部一起运行时，把两阶段的
`--families` 设为 `all`，并从相应 all-family pilot 冻结完整网格；不能拿只有 P01
的冻结文件直接声称其他条件也已 pilot。示例预算：全部宽网格 pilot（3 个 seed，
30 轮）约 3,363 episodes、5,828 万次生成；先查看当前 manifest 的准确预算。

`freeze` 默认要求临界区间已解析；确实没有转变的条件可显式 `--allow-censored`，
其含义是保留未解析状态。不能把缺失阈值填成拟合值。主实验使用独立 seed，且代码、
prompt、horizon 和采样参数应与 pilot 固定协议一致。改协议需重新 pilot。

P07 用同一冻结对照网格和 seed 分别运行每个权重固定的模型；每个服务使用独立输出
目录。主文／附录分析可读取多个完成目录，输出调用审计、边界与指数、bootstrap、
阈值敏感性、固定 K 分析、held-out response 预测等表。真实数据不足时保留缺失状态。

```bash
python -m paper_experiments.analysis runs/main-p01/real/RUN_HASH \
  --output runs/main-tables --bootstrap-draws 5000
```

## 6. 正式论文出图：拒绝旧数据与自动回退

**新实验结束后只使用下面的新出图入口。** 它直接读取指定 run 的 manifest、完成记录
和模型轨迹，不读取旧 CSV、旧图片、v3 outputs，也不会按文件修改时间猜哪个结果最新。
当前论文包含 teaser 与三张结果图；附录没有额外图片。对应关系固定在
`paper_experiments/paper_figure_catalog.json`。

**沿用原来的画图代码和样式。** 新入口只校验数据并适配字段，然后直接调用
`paper_experiments_v3/figures/make_paper_figures.py` 的原绘图函数：Fig. 2 双面板
（崩溃概率、episode severity）、Fig. 3 缩放拟合、Fig. 4 分组森林图。旧 CSV
读取函数不被调用。Teaser 保留原有静态美术和布局；其 A/B 曲线区域使用新数据
重新绘制。仓库中的 `teaser_layout.pdf` 已移除原曲线，并非旧结果 PDF。

```bash
python -m pip install -e '.[plot]'
scripts/build_paper_figures.sh wolf-policy WEIGHTS_REVISION runs/figures-release-01 \
  runs/main-p01/real/P01_RUN_HASH runs/main-p04/real/P04_RUN_HASH
```

如果一个完整主实验 run 同时包含 P01/P04，只传该目录即可。替换示例路径和 revision。
正式图要求：

- 真实 `vllm`、`main` 阶段、当前实验代码、冻结网格、同一模型及采样协议。
- revision 必须为 40 位权重 commit，或 64 位 SHA256（允许 `sha256:` 前缀）。
  这是记录格式约束，实际服务权重仍需与你保存的 server manifest 对照核实。
- P01 六个论文规模、P04 两个论文规模及全部已注册干预，完整 30 轮、至少 12 个配对
  主实验 seeds；每个 α 都有相同 seeds，包含 α=0。
- 传入的 manifest 全部 episodes 完成；每个图源 episode 的请求、输出、动作和日级
  失败记录相互一致；不会只选成功子集或把 mock／pilot 当正式数据。

任一条件不满足就报错，**不生成正式图包，也不复制旧图补位**。没有临界转变是允许
的实测结果，会明确显示未解析／删失；缺失实验数据则不允许出图。图中原来写死的
阈值数字、坐标范围及结果方向已改为由新数据决定；点、拟合和区间全部重新计算。
Teaser 的静态机制示意保留，A/B 结果面板与 Fig. 2/3 使用同一组新数据图形。

图包包含四张 PDF、四张 PNG、逐图源 CSV，以及 `figure_manifest.json`。manifest
保存具体实验 run、job IDs、模型 revision、数据和图片哈希。输出目录必须是新的，
不能覆盖一个已有图包。改变图样式只需重新生成图包；改变实验／prompt 后则必须使用
相应新实验数据，不能借旧结果生成新版本正式图。

安装到论文前先验证图包：

```bash
python -m paper_experiments.figure_bundle verify \
  --manifest runs/figures-release-01/figure_manifest.json
python -m paper_experiments.manuscript_figures install \
  --paper-dir /ABS/PAPER_SOURCE \
  --manifest runs/figures-release-01/figure_manifest.json
python -m paper_experiments.manuscript_figures check \
  --paper-dir /ABS/PAPER_SOURCE \
  --manifest runs/figures-release-01/figure_manifest.json
```

`install` 才会替换论文的四个 PDF；默认 `check` 只读。安装前检查实际 TeX 引用，
安装后逐文件核对哈希。旧 PDF、未知图、引用绕到其他目录、图文件或源 CSV 被手改
都会导致失败。脚本不改 captions、正文数值或表格；这些需要按新结果另行更新。
审查需要访问原实验记录，建议在 GPU 服务器上带着论文源码目录完成安装和验证，
再传送生成的论文材料。不要删除被图包引用的原 run 或改其路径。

`AuthorKit27/` 未纳入 Git，若要在服务器安装图片或编译整篇论文，需要另行复制完整
论文源码及所有 TeX 输入文件（包括所引用的 `AnonymousSubmission2027_v3_arxiv_supplement.tex`）。
检查器会报告缺失输入，不能静默跳过。仅运行实验、分析和生成图包不需要这一步。

旧 v3 的历史数据 CLI 默认拒绝执行；仅显式 `--allow-historical-data` 才会读取历史
结果。这些图片不被新版论文检查器接受。两个入口复用同一套原绘图函数，但使用
各自显式指定的数据来源；正式入口不会回退到旧数据目录。

## 7. 断点续跑、多进程与错误处理

### 7.1 用 tmux 分开管理服务、实验和统计

服务、实验 runner 与统计分别占用会话，避免关闭 SSH 时任务中止，也避免统计
操作误占正在运行的实验终端。以下绝对路径仅是**本次 AutoDL 服务器的具体示例**，
其他服务器需改成自己的目录：

| 用途 | 本服务器配置 |
|---|---|
| 仓库 | `/root/autodl-tmp/when-harm-scales` |
| 部署脚本 | `/root/autodl-tmp/wolfbench-setup` |
| 服务环境 | `/root/autodl-tmp/envs/wolfbench-server` |
| 客户端／分析环境 | `/root/autodl-tmp/when-harm-scales/.venv` |
| 服务会话／最新脚本 | `wolf-vllm`／`start-vllm-compact-json.sh` |
| 诊断执行会话／最后使用脚本 | `wolf-pilot`／`run-remaining-diagnostic.sh`、`attempt-unseen-once.py` |
| 诊断统计会话／最后使用脚本 | `wolf-report`／`finish-diagnostic.sh` |
| API／served model | `http://127.0.0.1:8000/v1`／`wolf-qwen3-8b-json` |
| 最新输出根目录 | `/root/autodl-tmp/when-harm-scales/runs/qwen3-8b-pilot-compact-json` |
| 最新 run 子目录 | `real/9ae15943ec09a057` |

本次诊断已经结束。先查看现有会话；已有服务或 runner 时只连接查看，不再启动
第二份。已退出的会话可能不再显示，此时读取留存日志与报告即可：

```bash
tmux ls
tmux attach -t wolf-vllm
# 离开当前会话后，再连接另一个：
tmux attach -t wolf-pilot
tmux attach -t wolf-report
```

离开会话时按 **Ctrl+B，松开，再按 D**。随后可以断开 SSH；重连服务器后再次
`tmux attach` 即可查看。不要用 Ctrl+C 代替 detach，因为它会向当前进程发送中断。
tmux 仅保持进程会话，不能防止服务器关机、服务崩溃或租赁实例停止。

在独立统计终端激活客户端／分析环境，单独运行第 5 节的分析命令。使用实际的新
`run_dir` 和新的统计输出路径；本次不完整 pilot 的统计只作为诊断，不是正式
结果。最后使用的 `finish-diagnostic.sh` 在保留失败和缺失状态的前提下输出
coverage 明确的诊断表与摘要，并保留验收报告及 21 个条件的尝试状态。
`diagnostic-analysis.exit` 为 0 **只表示统计程序执行成功，不表示 pilot 验收
通过**。本次验收仍是 20 个完整完成、1 个失败。更换实验输出目录时，统计脚本
的目标也必须同步；不能把旧 `complete-pilot-json.sh` 的成功路径当作本次结果。
不要在已有统计任务的同一 shell 中启动第二个监控。服务健康与最近的实验输出
可以在另一个终端只读查看：

```bash
curl --fail http://127.0.0.1:8000/v1/models
tmux capture-pane -p -t wolf-pilot -S -80
```

最新服务启动脚本为
`bash /root/autodl-tmp/wolfbench-setup/start-vllm-compact-json.sh`。
`plan-pilot-json.sh` 已经创建本次 manifest；`run-json-validation.sh` 只用于
首次单次校准加 pilot 运行，校准禁止重复，不能用于续跑。`run-pilot-json.sh`
是最初的顺序执行脚本，直接重跑会再次触及已失败 job，因此不作为本次诊断的
后续入口。

最后的诊断脚本 `run-remaining-diagnostic.sh`／`attempt-unseen-once.py` 仅尝试
未尝试 job，现已完成全部 21 个条件的覆盖；不应再次启动，也不重试失败条件。
统计脚本 `finish-diagnostic.sh` 与结果一并留档。旧 `run-pilot-c32.sh` 和
`run-pilot-compact.sh` 保留用于前两次失败协议的审计。当前交接以查看诊断结果
和定位生成稳定性问题为主，不自动续跑、更换配置或启动正式全量实验。

### 7.2 固定 manifest 续跑与分片

以下是可恢复中断时的通用操作，不用于重试第 4.3 节已记录的模型生成失败。
需要继续同一 manifest 时直接执行 `run`，不重新 plan：

```bash
python -m paper_experiments.runner run \
  --manifest runs/main-p01/main.manifest.json --output runs/main-p01
```

完成的 episode 校验结果／trace 哈希后跳过。未完成的 episode 整体重跑，不会把半轮
结果算完成。请求仅对暂时网络／服务错误重试，保持原 seed 和 payload；schema 失效、
截断、模型拒绝会中止，**没有自动规则 fallback**。更改 prompt、代码、模型配置或
输出完整性会阻止错误续跑。进程被强制杀死后可能留下 `.lock`，确认原进程已退出后
仅删除相应锁再重启。

多 worker 使用同一个 manifest，不重复创建，按完整 episode 分片：

```bash
# 两个终端分别运行 index 0 与 1，避免同一 index 同时启动两次。
python -m paper_experiments.runner run --manifest runs/main-p01/main.manifest.json \
  --output runs/main-p01 --num-shards 2 --shard-index 0
python -m paper_experiments.runner run --manifest runs/main-p01/main.manifest.json \
  --output runs/main-p01 --num-shards 2 --shard-index 1
```

同一服务上的 workers 共享推理容量，总并发相加；更多 worker 不一定更快。
先用单 worker 测试。跨多台服务器时，分别建立与各 endpoint 对应的 manifest，
保留模型及环境记录；不要篡改已冻结 manifest 的 endpoint。

## 8. 本次实现的研究边界

- 规则控制器只出现在显式 rule/mixed/factorial 对照中；新的数值对照使用相同可见输入，
  不宣称重现 v3 的原策略。Watts null 是单独标识的解析参照。
- N 仅计入参与交易与传播的主体。被动 pooled liquidity 不作为额外 LLM 人口；旧设定
  的攻击者初始资金为普通 agent 的 5 倍，本版保留并需在论文报告。
- 自然语言正文由模型生成、阅读；传播只走一跳，下一跳需要下一轮 agent 明确选择。
  数值 sentiment/intensity 同样由发送者输出，**未验证与文字语义一致**，应审计。
- S3/S4 接收上一轮可见 microstructure；基本面真值、攻击标签、true wash share 和
  real-versus-wash volume 不进入模型观测。私有估值是带噪声的信号。
- S4 精确实例化 K 个攻击者，对手候选采用对称环邻居，wash 需双方相反方向的互选意图。
  wash 沿用净零往返成交的环境语义，受资金／库存和名义预算约束。自由攻击时机下，
  S4 全 horizon 计算跌幅，且只能把先前轮次的 fake liquidity 与后续跌幅组合为失败；
  不套用旧规则攻击的固定日历窗口。新策略不设置旧防御实验的 grace period。
- 从众和 deliberation 是接收方 prompt 干预，注意力是实际收件箱截断；需要检查实际
  行为。`no_feedback` 冻结公开市场观测，资产结算仍按实际价格，不能据此宣称消除了
  所有经济反馈。`no_multihop` 禁止普通 agent 发消息，是 source-only 对照。
- `sender_return_annotation_off` 只删除一项收益注释，不能关闭模型隐式学习信任。
  信息指标中的 D_N／CMI 衡量**数值社会摘要**与实际净成交的关系，不包括全部语言语义；
  语言作用应通过 content ablation 及实际行为对照另行判断。LLM 没有已知 QRE action
  probabilities，相关理论概率／熵字段明确留空。
- full text／sentiment only／neutral text 使用同一投递规则和初始条件；策略反应不同
  后，实际会话轨迹可以分叉，因此不是逐消息完全配对的反事实重放。
- collapse 中的社会级联按攻击者来源和显式 reshare 链追踪。prompt 要求改写原消息
  也引用来源，但模型未引用来源的新 post 无法自动归因。因此这是显式来源曝光指标，
  不声称覆盖全部语义传播，也不把挑战消息自动判为有害。结果保存该指标定义和
  `message_semantics_validated=false`，需要结合文本轨迹、行为及语言消融解释。

代码和脚本能支持新的实证协议；是否出现临界转变、LLM 与规则是否不同、语言是否
改变机制，必须由真实实验决定。历史探索及先前论文附录依赖见
[归档说明](legacy_experiments/README.md) 与 [原稿实验映射](legacy_experiments/final_paper_experiment_catalog.json)。

## 9. N=50 原始提示与优化提示的探索性对照

`paper_experiments.n50_prompt_study` 单独规划 S1、50 人、30 轮，每个 LLM
agent 每轮调用一次。K 为 `0,1,2,3,5,8,12,20`，不把取整到相同 K 的比例
重复算成独立条件。单一 N 不能检验有限尺寸指数或规模效应。

- calibration：seeds 2101–2103，原始 v0 和当前 numerical rule 对照；
  48 episodes，其中 36,000 次 LLM 生成。
- evaluation：seeds 3101–3103，同 seed 的 v0/v1 和一份共享 rule 对照；
  72 episodes，其中 72,000 次 LLM 生成。v1 是一次预先写定的提示澄清，
  不根据评价结果反复优化；无差异或未出现转折也是应保留的结果。
- v0 原文保留；v1 明确角色偏好、订单单位、共享预算、JSON 字段、引用和事实记忆。
  两版采用同一输出 schema、观察、资金、随机落点、模型和采样设置。
- 新协议为合法 ID 使用定长正则。vLLM 0.33 的 xgrammar 不支持同一字段
  同时设置 pattern 和 maxLength，故不重复声明该长度限制。
- 本轮明确采用 temperature=.7、top_p=.8、top_k=20、min_p=0、
  enable_thinking=false、max_tokens=2048、concurrency=32；这些参数进入
  manifest、请求哈希和 provenance。服务仍为 8192 context / 64 active sequences。
- `placement=random` 已修复为固定 seed 的真实随机节点映射；旧顺序落点、
  无界 ID 的 pilot 不与本轮混合。角色信号噪声与攻击者五倍初始财富仍保留。

先用包含 `kind/model/model_revision/base_url/concurrency/max_tokens/temperature/
top_p/top_k/min_p/timeout/retries/api_key_env/chat_template_kwargs` 的 backend JSON
规划独立目录。JSON 不保存密码或 API key；key 仅通过指定环境变量读取。

```bash
python -m paper_experiments.n50_prompt_study plan --phase calibration \
  --backend-json backend.json --manifest study/calibration.manifest.json
python -m paper_experiments.n50_prompt_study plan --phase evaluation \
  --backend-json backend.json --manifest study/evaluation.manifest.json
python -m paper_experiments.runner run --manifest study/calibration.manifest.json \
  --output study/calibration --limit 1
```

校准计划首集是 K=5、seed2101。确认 1500 次真实决策完整后，去掉 `--limit 1`
继续同一 manifest；已完成首集自动跳过。输出失败应保留并停止，不能反复重新
采样直到成功。协议修复使用新目录和新 manifest。原始 protocol 的 HTTP 400
兼容性失败保存在 `runs/n50-prompt-study-20261109`，修复后运行目录为
`runs/n50-prompt-study-20261109-v2`，tmux 会话为 `wolf-n50`。

```bash
python -m paper_experiments.n50_prompt_study report --run-dir REAL_RUN_DIR \
  --output NEW_REPORT_DIR
python -m paper_experiments.n50_behavior_report --run-dir REAL_RUN_DIR
```

报告分别记录失败、待运行、完整且通过覆盖校验的 episode。旧 collapse 与独立
市场终点并列；角色统计包含请求与实际执行、仓位预算裁剪、显式消息动作、按资产
净成交和重复文本。3 seeds 的二值概率只有四档，不作精确阈值或显著性承诺。

## 10. 参数化论文复跑（当前：20 人、3 seeds）

用户已将当前任务改为先跑原 PDF 的适用实验，固定 20 人、30 天、每日直接决策、
Qwen3-8B、v0。上一节的 N50 队列已取消，已完成的结果保留为独立校准数据；
prompt v1 优化和五个跨模型比较都不在当前执行队列。

统一入口是 `paper_experiments.paper_replication`，不再按人数复制脚本。
以后只改变 `--size`、`--seeds`、`--horizon` 和 backend JSON 中的模型/采样参数。
每个批次的 manifest、原始轨迹和结果分别保存，避免覆盖旧数据；这是审计工件，
不是新增实验实现。代码冻结后变更参数需重新 plan；恢复同一批次只需再次 run。

```bash
export PYTHONPATH=src:.
python -m paper_experiments.paper_replication plan \
  --size 20 --seeds 4101,4102,4103 --horizon 30 \
  --backend-json backend.json --output runs/paper-study

# 首集是当前完整计划中的真实 episode，可原地续跑，无重复计算。
python -m paper_experiments.paper_replication run \
  --plan-dir runs/paper-study --limit 1 --no-report

# 使用项目 Python 路径替换 .venv/bin/python，或先激活环境。
tmux new-session -d -s wolf-paper \
  "PYTHONPATH=src:. .venv/bin/python -u -m paper_experiments.paper_replication run --plan-dir runs/paper-study > runs/paper-study/run.log 2>&1"
tmux attach -t wolf-paper
```

实验自动跳过通过 hash 检查的完整集，遇到推理/数据错误停止并保留失败记录，
不会规则回退或重新采样直到出现期望曲线。运行状态在 `execution-status.json`，
末尾自动生成 CSV、JSON、图和覆盖报告，入口为 `latest-report.json`。

```bash
python -m paper_experiments.paper_replication report \
  --run-dir runs/paper-study/results/real/MANIFEST_HASH_PREFIX \
  --protocol runs/paper-study/protocol.json --output runs/paper-study/manual-report
```

当前 N20 清单为 **231 个唯一 episode、119,970 次计划 LLM 决策**：
195 集全 LLM，18 集混合配额对照，9 集纯规则对照，9 集 Watts 数学对照。
同一条件可对应多张图/多张表，只计算一次。N50 参数下则为 366 集、447,930 次。
这些是计划请求数，不含失败重试；运行时间必须用目标规模的真实吞吐重新估计。

清单包含 S1 主曲线、fixed-K、boundary-support、原生流动性、六个耦合干预、
控制器配额、S2–S4、clean-market replay/first-hop、角色组成与 Watts null。
未添加论文没有报告的整包 P05 或新语言消融。流动性 q=0/q=1 各增加同 seed
的 K=0 参考，支持净损失配对统计。原始 α 网格按 `round(alpha*N)` 投影、K 去重；
N20 最小非零占比是 .05。fixed-K 保留 K=1,3,5,8,12（K12=.6），只有原
boundary-support 按 K/N≤.32 过滤，因此 N20 的边界支持为 K=2,4。

必须保留的解释边界：

- 固定 N 无法拟合有限尺寸指数、N 方向的响应面、留一规模预测或跨规模稳健性。
- 原 QRE 精度改为明确标记的 deliberation 提示代理，不等价于数值 QRE β。
  联合干预同时改变该代理、从众提示、注意容量和图度数；baseline 保持原 v0。
- 原 `legacy_score` 没有独立全 LLM 定义，不能把 mixed 别名重复跑作对照；
  原表21的 mixed-minus-legacy 差异不填造。当前规则分支不是旧 v3 策略。
- 标准/双倍配额沿原 N≤100 分支为良性/恶性3/2及6/4，按可用人数裁剪；
  此处也是每日直接决策，和旧五日规划含义不同。
- replay 使用同 seed、同协议、K0 的真实预决策市场轨迹；市场执行/持仓仍为
  treated 状态。first-hop 同时禁用全部良性发言，因此不是纯粹关闭转发深度。
- 主实验中的所有人口代理确实逐日由模型决定；规则和数学对照是有意保留的
  对照分支。环境撮合、价格清算、流动性提供者不作为 LLM 人口计数。
