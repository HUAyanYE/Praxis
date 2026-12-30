# Praxis — 项目级 AI 协作上下文

本文件为 `Praxis` 仓库的**项目级开发与架构协作约束**（独立于用户的个人长期知识库 `PersonalWiki`）。

## 1. 项目定位与当前阶段
- **核心定位**：极薄、本地主权可控的 Personal Agent 微内核平台，围绕五大支柱演进：
  1. 轻量微内核平台（零重型运行时进内核）；
  2. 沉淀并理解用户的长期记忆、工作习惯与决策边界；
  3. 可插拔执行器（`Executor`）；
  4. 可插拔信息收集源（`Source`）；
  5. 结合输入信息与执行进度，主动发起**有用且必要**的决策推荐。
- **当前阶段**：M1–M5b 核心底座已落地并经全量自动化测试验证（记忆 WAL/L1/Wiki、审批门与污点追踪、外部执行器注册与 Worktree 闭环、三层 Skill 自进化）；**M5c（Eval 框架）暂缓**，主航道转向补齐 `Source` 统一信号面、`Decision Recommender` 主动决策面以及 `Channel` 交互层解耦瘦身。

## 2. 架构硬约束（任何设计与编码不得违背）

1. **数据主权与纯文本事实源**
   - `PersonalWiki`（长期认知真值）与 `PersonalLog`（不可变事件 WAL）物理隔离，均以纯文本 + Git 为唯一事实源；
   - 任何数据库（如 SQLite FTS5）仅作为可随时销毁重建的派生缓存（`.cache/`）。

2. **轻量微内核与三类外设正交解耦**
   - 内核对外严格划分三类正交接口：**`Channel`（电脑/手机双向交互控制端）**、**`Source`（单向信息收集源）**、**`Executor`（可插拔执行器）**；接入协议分离，但有效语义事实统一汇入 `PersonalLog`。
   - **重型能力红线**：绝不将 Docker、无头浏览器、本地向量库/模型权重、常驻重守护进程或特定平台 SDK 写入微内核；一律通过外设契约按需接入。
   - 代理角色与流程风格（Role / Skill）归属 Praxis 自身配置层，不得反向污染 `PersonalWiki/00-Me/`；项目绑定型经验留在各自仓库或对应 `space:<name>`。

3. **无会话连续流与 Worker 协作**
   - 主交互流为单条无界连续流，任意时刻有且仅有 1 个活跃物理 Epoch，基座人格永久不变，严禁回改活跃前缀破坏 KV-Cache；异步变化以 `[State Delta]` 尾追加。
   - 所有专业角色与重型隔离任务走 `Ephemeral Worker`，支持 `Detached` 后台托管、`Local Attach` 电脑端零延迟直连与 `Task Relay` 跨端中继直连；任务结束经 Exit Hook 强制归流进 `PersonalLog`。

4. **外紧内松、精细信任分级与三层治理**
   - 不可逆副作用与权限隔离必须在确定性代码层硬锁死，绝不依赖 Prompt 软祈祷。
   - 信任分级按来源精确标定：**`Channel` 本人交互 = `owner`**，本地/自有传感器采集 = `derived`，外部他人消息（邮件/GitHub）、公网内容与外部 Worker 返回 = **`external_untrusted`**；链路一旦混入 `external_untrusted` 即单调置位 `tainted = true`。
   - 资产与规则演进遵循三层边界：Tier 0 物理硬禁（禁生成脚本、禁碰 `builtin`/`user`/`locked`、禁自动真删）；Tier 1 高可信局部可逆自治 + 快照账本 + 事后简报；Tier 2 污点/全局/Role 变更/隐私降级/冲突/实战晋升必须走审批门由人决断。

5. **主动推荐「有用 × 必要」与克制瘦身原则**
   - 信息源入口必须先做 0-LLM 确定性前置降噪；主动决策推荐必须同时满足「必要（真实拐点、超出自治边界、存在不作为代价）」与「有用（跨源融合洞察、离散可执行选项、直连执行与边界反哺）」，严禁无意义提醒噪音。
   - 严禁为假想需求堆砌重型框架或向用户暴露过多内部运维复杂度；持续推进交互展示层与内核逻辑解耦瘦身，每个里程碑交付的都应是可长期演进的正交模块。

## 3. 文档与代码修改规范
- 任何架构边界或主航道变更必须同步修订 [01-architecture.md](docs/01-architecture.md) 及对应文档，坚持整体语义重写而非打补丁式堆砌；
- 新增或重构 `src/praxis/` 模块时，须同步维护活架构声明 [architecture-map.yaml](docs/architecture-map.yaml) 并执行 `praxis map --build` 更新离线交互图谱 [architecture-map.html](docs/architecture-map.html)（`pytest` 会强制校验零漂移）；
- 每次提交前须通过全量 `pytest`、`ruff` 与 `pyright` strict 检查，且在用户显式确认后再执行 `git commit`。
