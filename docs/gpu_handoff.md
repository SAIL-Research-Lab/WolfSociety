# 校准与 GPU 工程交付

这套流程把真实资料、正常市场拟合、测量协议、模型调用和原始轨迹一起封存。
`run-handoff` 是 GPU **工程预实验**入口；它不接受正式实验模式。正式研究还需要跨日市场验证、目标社群网络与人类行为验证，以及 GPU 实机行为和成本检查。

## 两套数据的用途

- Binance 官方 BTCUSDT / ETHUSDT 2023、2024 年小时级现货档案：2023 年提供训练目标，2024 年作开发验证。保存原 ZIP、发布者 CHECKSUM、下载与解析记录；缺失时段不插值，不把跨缺口收益当一小时收益。小时条不能推断挂单、撤单、深度、参与者财富或个人交易概率。
- LOBSTER AAPL 2012-06-21 L1 免费样本：只用于当前订单簿工程开发。训练段决定价格单位、参考价格、数量尺度和探针数量；同一时间戳不会跨训练/验证边界。L1 消息只覆盖所请求价格范围内更新，不能当成全市场订单流。

两者不构成同一市场的联合验证。AAPL 参数不能直接用于 BTC/ETH；GME 社交图也不能直接充当加密货币社群。
公开可下载与可再分发是两回事，来源及许可状态见各数据包。数据不会作为 Python 包的一部分发布。

## 构建资料与正常市场拟合

```bash
python -m wolfbench market-data --output /data/hourly-market
python -m wolfbench calibrate-orderbook --archive /data/LOBSTER_sample.zip --output /data/market
python -m wolfbench fit-market --calibration /data/market --output /data/market-fit
```

拟合只跑 K=0，固定候选网格与种子，对照训练段价差和最优档深度选择正常交易规则参数。每个候选、失败及误差都保存；选参后另用新种子验证，真实后段只作误差描述。它是两个市场统计量的开发拟合，不是整个人类金融市场的经验验证。同步步没有擅自换算成秒或小时。

账户财富、网络、人格与每步行动规则的设计假设必须与观测统计分开阅读。禁止为了放大攻击效果重新选择正常流动性参数。

正常订单量固定为训练段 P50，并继续受每人的共同额度与可用资金/库存限制。额度是允许的上限，不能当作每次必下的数量。开发期间修订过的政策与已查看的验证资料必须保留版本记录；重新跑一遍不会重新获得盲测资格。

## CPU 验证与交付计划

```bash
python -m wolfbench prepare-handoff --calibration /data/market \
  --fit /data/market-fit/summary.json --backend rule --output /runs/rule-plan.json
python -m wolfbench run-handoff --calibration /data/market \
  --fit /data/market-fit/summary.json --config /runs/rule-plan.json --output /runs/rule-pilot
```

将 `--backend rule` 换成 `--backend mock` 会冻结 4 个高度数节点，使用显式标记的 hold fixture 检查完整模型路径。Mock 不产生真实推理，也不提供模型行为有效性的证据。计划可在启动前编辑人口、种子、时长、K 网格、放置方式和预算；启动后封存，输出目录不得已存在。

新版探针在跨 K 固定的普通人 cohort 上，分别测训练 P50/P90/P99 去重后的订单量。每档都是独立克隆，不能将多个档位当作独立样本。较大请求按共同每步预算拆单，全部预定请求都进入分母。固定退出量与全库存分开报告。
探针背景只允许已有 N 个账户中非请求 cohort 的账户继续正常规则交易，有真实现金/库存约束；无额外做市商或补贴。探针不续传社交消息，这个市场隔离假设必须在解释结论时保留。

“固定请求未成交比例”与“完整持仓剩余比例”是不同问题。不能把旧全库存退出的约 99% 剩余率与新固定 100 股请求的剩余率直接比较后声称流动性改善。总持仓仍在结果中保留，只有预定退出请求构成新探针分母。

## GPU 服务器

使用服务器上验证过的 vLLM 环境。仓库的可选 requirements 文件面向特定硬件，不是所有 GPU 的通用驱动安装器。
选定模型后将 `MODEL_REVISION` 设置为真实权重仓库的不可变 40 位 commit，tokenizer 同步固定；禁止使用 `main`。

```bash
export MODEL='实际模型仓库或固定权重目录'
export MODEL_REVISION='实际的40位权重commit'
export SERVED_MODEL="$MODEL"
export SERVER_MANIFEST=/runs/gpu-session/server.json
export PYTHON_BIN=/path/to/gpu-env/bin/python
export VLLM_BIN=/path/to/gpu-env/bin/vllm
bash scripts/serve_vllm.sh
```

另一个终端准备并执行计划：

```bash
python -m wolfbench prepare-handoff --calibration /data/market \
  --fit /data/market-fit/summary.json --backend vllm \
  --model "$SERVED_MODEL" --model-revision "$MODEL_REVISION" --output /runs/gpu-plan.json
python -m wolfbench run-handoff --calibration /data/market \
  --fit /data/market-fit/summary.json --config /runs/gpu-plan.json \
  --server-manifest /runs/gpu-session/server.json --output /runs/gpu-pilot
python -m wolfbench analyze-handoff --batch /runs/gpu-pilot --output /runs/gpu-reanalysis
```

默认端点为本机 `http://127.0.0.1:8000/v1`；远程端点用 `--base-url` 明确指定。
凭据只从 `VLLM_API_KEY` 环境变量读取，不放进计划或命令参数。
启动清单是操作者记录，不是服务器权重的远程证明；还需要归档模型文件、tokenizer、GPU/driver 清单和启动日志。

默认 GPU 计划为 32 人、4 LLM 节点、48 步、3 种攻击、3 个独立世界种子、4 个 K 值，最多 6,912 个逻辑请求。
默认无重试、每请求最多 64 个输出 token，输出预算上界 442,368 token。输入 token 由服务端实报，未被这个输出预算覆盖。模型若需要思考 token 或更长回答，应先用小计划检查，再明确调整预算，不能在运行中静默改配置。
实际模型采用合法候选动作选择；并不生成任意文本或完整自由交易策略。详见 [控制器约束](gpu_controller.md)。

## GPU 实机验收

先将计划缩成单 seed、K=[0,1]、短时长与少量 LLM 节点，保留至少 3 个攻击步和恢复期。确认真实请求可返回严格 JSON、正确模型标识和完整 token usage，最大提示在真实 tokenizer 下未超服务端上下文限制，然后才运行默认工程计划。

验收需要：

1. `report.json` 的全部运行通过且源码未变化；独立 `analyze-handoff` 复算一致。
2. 每个真实请求存在原始提示、响应、usage、attempt 与失败记录，无 Mock、无回退、无缺失 K 或种子。
3. 账户守恒、共享预算、信息可见性、探针需求及分母重放通过；检查大量 hold/拒单、上下文溢出和探针地板/天花板效应。
4. 保存 GPU 型号、UUID、驱动、CUDA、实际服务 vLLM/Python、模型/tokenizer 文件身份，以及吞吐、峰值显存和总输入/输出 token。
5. 根据工程结果冻结正式计划前，完成目标市场与人类行为验证。工程通过不等于能够声称 Nature 级别的发现。

每次模拟写入压缩原始轨迹、模型审计和逐次 ledger，失败即停止派发后续世界。已有成功运行与失败记录均保留；失败批次不可进入配对分析。分析输出以独立世界 seed 为单位，不提供小样本显著性或预设攻击方向。
# 与当前股票社群设计的关系

本文描述 0.3 的同步步工程交付协议，不是 0.4 的 200 人、10＋30 交易日实验入口。新版使用条件计划和有限在线 LLM 复核，操作说明见 [股票社群环境](stock_society.md)。不得把旧工程包的参数、性能或科学状态直接沿用到新版研究。
