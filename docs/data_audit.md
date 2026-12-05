# 第一阶段公开数据审计

当前结论：已取得真实公开文件用于审计与开发；尚不能通过真实人类金融社群的科学验收。此结论不因工程测试通过而改变。不能据此标记 `environment-v1`，也不能把任何已看过的样本改称最终盲测集。

## 复现入口

在仓库根目录执行（下载需要网络；审计完全离线）：

```sh
.venv/bin/python -m wolfbench.core.data_audit fetch --out ../output/stage1-20261205/data
.venv/bin/python -m wolfbench.core.data_audit audit --out ../output/stage1-20261205/data
.venv/bin/python -m pytest -q tests/test_core_data_audit.py
```

下载总上限 150,000,000 字节，TLS 验证开启。下载 manifest 记录来源、版本、UTC、字节、SHA256 和失败接收字节；GitHub connector 的小文件另有 manifest，按 Git blob SHA 验证原始字节。已存在缓存哈希不符会报错，不会静默替换。Zenodo ZIP 同时核验发布方 MD5。本阶段不执行下载的源码，不加载 pickle，不对推文 ID 发起 hydration，不登录或购买数据。下载过期链接或超时会保留失败记录；未取到的文件不会计为可用数据。

`audit.json` 是机器可读结果，包含每份实际 CSV 的字段、行数、缺失/重复、时间覆盖与采样观察；`semantic_manifest.json` 记录单位证据及未知项。ZIP inventory 检查绝对路径、上级路径、反斜线和符号链接。只选取有界 CSV/源码/说明文件供静态检查，解压总上限 80 MB，推文 ID 列表留在压缩包中。派生文件的 CRC、SHA256、源 ZIP SHA256 写入 `zenodo/extracted_manifest.json`。

## 数据字典与证据边界

|来源|实际字段/对象|单位与采样|不能据此推断|
|---|---|---|---|
|[LOBSTER 官方样本](https://php.lobsterdata.com/info/DataSamples.php)|AAPL 2012-06-21 一级盘口，message 六列 `time,event_type,order_id,size,price,direction`；book 四列 `ask_price,ask_size,bid_price,bid_size`|事件时间，秒/日；数量股；价格为美元乘 10,000；方向为挂单方。row k 的 book 是第 k 条事件之后的状态。详见[官方格式](https://php.lobsterdata.com/info/DataStructure.php)|订单 ID 不是自然人 ID；1 个旧交易日不能代表 GME 2021 或现代整个市场。相同时间/相同盘口不自动视为坏记录。时区不从 CSV 猜测|
|[WSBCausality 固定版本](https://github.com/RiegelGestr/WSBCausality/tree/67d0942481b9cbdf16fa62135e9b989fafbe9557)|`GME_all_signals`: occurrences,volume,close,tweets,date,hour；313 行、45 日、2020-12-01—2021-02-04|已加工聚合序列；观察到小时 9,10,11,12,14,15,16。不能补出 13 点。价格/成交量复权和社会计数加工基准未完全核实|不是逐账户行为；没有有害身份、真实曝光、真实逐账户成交。日期重复是同日不同小时，不能直接去重|
|同上 `*_input_ccm/dcca`|occurrences,volume,price，无日期|可见负值，已预处理；GME 809/1019 行；不能把列名当原始股数/美元/计数|不能自行把行号映射到交易日，不能声称独立留出|
|同上 `users_stocks_jaccard_overlap`|股票对的 Jaccard/overlap、用户数量、日期；458 行|聚合重叠统计|不是 user-user 边，不是完整社交网络|
|同上 `screenshot_ocr`（以 manifest 的实际下载状态为准）|截图名、启发式文本标志、推断金额|作者源码按关键词/金额阈值过滤并取金额最大值；原始截图未随仓库提供|不是真实交易流水或真人行为金标准；不能把 OCR 金额直接当经核验的账户资产|
|[meme-stocks v1.1](https://github.com/danielverd/meme-stocks/tree/91c5e121bd1a8d53d1f14aa8225c367a81aa05d6)|无表头边表 `source,target,weight`；source 为原作者，target 为转发者，weight 为重复转发次数；用户 ID 保持字符串|按作者代码为每日观测转发图的最大弱连通分量；不是关注网络。GME0 小样本 22 节点、21 边、权重合计 23；无空值/重复边/自环；互惠率 0|遗漏孤立点、小连通分量、查询外用户；节点数不能作全社会人数或 harmful ratio 分母|
|同上 `data and code/GME.csv`|Date,Open,High,Low,Close,Adj Close,Volume；145 行|Yahoo Finance 历史日 OHLCV；2021-01-04—2021-07-30。美元报价/股数的通常解释需与提供方复权基准另核实；文件本身未载明时区或复权版本|不是逐笔成交；不能用 OHLCV 反推账户持仓或策略|

GME0 入度分位数 p50=1、p90=1、最大值=10；出度 p50=0、p90=1.9、最大值=9（分位数采用 pandas 线性插值）。这只是固定小样本的描述，不是拟合目标或总体参数。

Zenodo 原引用 `10.5281/zenodo.11664235` 是概念 DOI，实取的 v1.1 是[精确版本 10.5281/zenodo.14990932](https://doi.org/10.5281/zenodo.14990932)。完整发布包已下载：72,449,087 字节、MD5 `492bc9f2596f39d7e7e174008b74ca6c`、SHA256 `c8a81007842635c36cfb77ffa6bd4fd9bcc54c253a24e9f1954b218a7170fc19`。包内安全提取并逐份审计了 8 股票、608 份边表（合计 1,632,253 行；无缺失/重复边）和 8 份行情 CSV；每份行情 145 日。8 份 tweet ID 列表只做 inventory，不等于已取得推文文本、情绪或人格标签。生成脚本 `daily-edgelists.py` 在一轮中两次增加 flag，与 README 的“第 d 天”及实际连续文件编号存在对应疑点；未澄清前不将 GME0 或其他文件编号自动拼到行情日期。

LOBSTER 官方压缩包已下载，SHA256 `b50994786f2996ae3c349d6b11a07b412c981a417a17ece44f068f9e12e45058`；message 与 book 各 118,497 行，无缺失。时间范围 34200.004241176—57599.913117637 秒，无倒序；有 11,870 个重复时间戳、182 条完整重复 message、39,528 条完整重复 book，均保留原样并报告，不擅自去重。

## 切分与许可

所有本轮查看过的文件只属于 audit/development。示例按完整日期分组、60/20/20 边界并双侧隔离 1 天；它只验证切分代码能保持同日数据一起，1 天不是已论证的充分 embargo。真正窗口应覆盖特征回看、标签预测与网络构造期。必须先冻结转换、容差和单位，再收集新的日期/资产或独立事件；同一 GME 冲击下不同股票不自动构成独立外部验证。作者绘图代码按整段均值归一化，这种处理若用于预测必须仅在开发训练块估计。

WSB 仓库代码为 MIT；Zenodo 软件记录声明 MIT；两者均不能自动推出 Twitter/Reddit/Yahoo 第三方数据可自由再发布。LOBSTER 样本下载页未在本轮找到足以确认再分发权限的数据许可，标为 unknown。公开可读取与开放再利用是不同证据项。

当前缺口仍包括完整用户社交边及采样分母、真实曝光与账户交易联结、独立核验的 harmful 身份/比例标签、独立未查看验收数据，以及尚未确认的数据复用权限。聚合情绪、转发、GME 参与和价格剧烈变化都不能充当个人恶意标签。
