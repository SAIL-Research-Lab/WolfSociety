# 重构后的模块边界

版本 0.9.0；2026-12-08。当前股票社群入口为 `wolfbench.society`，详见 [股票社群环境](stock_society.md)：明确交易日历、五类异质参数、保持弱连通的受控拓扑、有限外部账户与条件计划控制器。其 α 分母只包括散户，外部账户单独核算。`society.interventions` 管理机制开关、局部攻击分配和实际传播通道；这些设置进入运行身份、预热隔离和配对分析。正式研究设计不再使用同步步诊断入口。

0.9 的性能边界：只在重新规划时构建完整观察，记忆按最新查询复用词项相关性，仍逐次计算近期性、排序与因果检查；缓存随查询改变和记录淘汰失效，不进入主体状态。不缓存 LLM 输出。订单簿观察单遍聚合报价，固定日历与日内固定统计复用，完整分支仍独立复制。账户账本和观察权限仍逐笔审计。

`artifacts` 统一严格 JSON 读取。社会轨迹分块编码为带校验和的 `.json.zst`，完整写入后才发布文件，拒绝覆盖；仍支持旧 `.json.gz`。每个世界保存和校验后释放完整轨迹，跨世界只保留配对汇总。独立审计脚本只依赖通用解压库，不导入模拟器。两类控制器验收共用 `check_society_controllers.py --protocol autonomy|cognition`。详见 [性能与验收](performance.md)。

`society.cognition` 新增有界个人经历档案、可解释检索与引用已有记忆的主观反思。规划调用同时输出可选反思、下次检索问题和持续意图，不额外触发调用；协议与旧路径兼容。`autonomy_validation` 重放来源和历史状态，独立脚本核对来源权限；详见 [认知协议](cognitive_society.md) 和 [研究路线](research_route.md)。

`society.autonomy` 定义独立的决策协议、自主计划、个人经历、信任修订与条件执行。`society.llm` 绑定协议、模型、提示与 schema 身份；`runtime` 使用同一市场和消息路由，普通人与有害意图者权限相同，跨 α 不更换控制器名单。`autonomy_validation` 从账本、曝光和此前计划核对记忆与行动；`trace` 导出研究者观察视图，禁止将其作为主体输入。详见 [自主金融社群](autonomous_society.md)。受控阶段模式作为回归参考保留，开放模式不调用攻击阶段脚本。

下述 `core.protocol/runtime`、`workflow`、`handoff` 描述保留的诊断协议及共享基础模块，用于回归验证。项目不提供旧的 paper_experiments、无限流动性池或历史结论展示页。

`core.protocol.StudySpec` 固定人口与资源，`build_population` 独立分配角色和控制器，`assignment(K)` 只改变意图。`core.design` 负责 α 整数化、事件切分检查及候选容差来源记录。

`core.market.LimitOrderBook` 是独立的整数订单簿；`core.social` 是有向、带时间约束的信息路由；`core.observed_network` 导入真实转发图，但只有在显式声明建模假说后才将边作为潜在曝光路径。图采样分母、转发次数与曝光概率不混用。

`attacks` 只生成三类攻击计划，不持有账户、不改变财富或权限，也不判定是否成功。运行器将计划中的公开动作交给市场/路由，将 family/phase/objective 单独写入审计记录。停止窗口后的撤单清理由 `attack_plan_applied` 记录，不能误当作额外普通动作。

`core.controllers` 定义公开观察、动作和统一预算契约，保留独立的未校准规则策略。`core.runtime` 先冻结同一时点的观察，再按独立外生排程执行；每人每 tick 至多一个市场动作（下单或撤单）和一个帖子。单笔数量上限由该人的冻结 profile 决定，不随其是否被分配有害意图改变。普通控制器拥有同样的撤单能力。S3 不获得更高挂单额度。

三个机制开关分别控制社交信息可见性、规则策略的滞后收益输入、规则策略的深度不平衡输入。报价和余额仍可用于定价与预算，因此这些是明确的局部通道干预。当前响应系数与曝光概率尚未校准，不能把功能接通称为机制已获科学支持。

`core.evaluation` 独立读取市场流水，验证账户结算，并在独立共享克隆内进行有限窗口退出和标准需求探针。剩余持仓、无需求、无 cohort、未恢复和缺失观测分别表示。

`core.data_audit`、`market_statistics` 和 `behaviour_audit` 保留本轮真实数据的核验与开发基线逻辑。`core.validate` 生成工程检查与科学闸门；科学验收仍待目标市场、传播、人类行为和联合事件验证。

`llm.backend` 保留可独立使用的严格传输、请求审计与失败处理。模拟控制器尚未接入经过验证的真人行为模型，不会因为后端能调用就放行 LLM 实验。

`figures` 保留通用论文样式、区间和配对图形，所有值来自显式输入，源 CSV 与导出文件哈希一并记录。绘图不拟合预定阈值，不自动补历史结果。

`workflow` 管理严格诊断配置、完整运行网格、失败流水和原始轨迹，分析复用 `core.evaluation` 独立回放与探针汇总核验。`artifacts` 集中维护 JSON 与文件身份，不依赖模拟模块。`core.readiness` 读取实际证据文件及独立研究范围；当前代码能力限制为工程原型，无法仅凭修改验收 JSON 放行正式实验。扩展经过校准的运行器时，需要同时实现人类行为接口、单位/市场模型与独立验证，再改能力声明。

旧导入 `wolfbench.stage1` 已改为 `wolfbench.core`，`Stage1Study` 改为 `StudySpec`。旧 `wolfbench.llm_runtime.backend` 改为 `wolfbench.llm.backend`。未保留兼容旧实验的别名，以便旧调用立即报错而不是悄悄执行不同协议。
