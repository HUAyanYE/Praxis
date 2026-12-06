# Praxis — Personal Agent Micro-Kernel Architecture

> **Praxis（实践闭环）**：面向个人主权、无会话连续流与分层异构控制的极薄 Personal Agent 微内核架构方案。
>
> 核心闭环：**实践事实流（Log / WAL） → 实时状态投影（L1） → 长期认知蒸馏（PersonalWiki） → 个人微内核调度与特种执行（Workers） → 新一轮实践检验**。

---

## 1. 为什么造 Praxis（核心问题定义）

现有 AI Agent 生态存在三组结构性错配：
1. **委托—代理冲突**：商业平台助手的目标函数绑死于平台留存与生态锁定，而非个人净效用；
2. **上下文与记忆熵增**：把长期知识、项目杂物、时间流水账和模型调教指令混装在同一空间，导致检索信噪比单调衰减与上下文腐化（Context Rot）；
3. **重型框架技术债**：底层模型每半年重构一次能力边界，重度绑定某家 All-in-One 开源 Agent 框架或重复造 Coding/Browser 轮子，必然沦为上游漂移的运维债。

**Praxis 的核心定位**：绝不重复造大厂卷生卷死的重型垂直执行器，只打造个人最薄、最稳、100% 本地主权可控的**主控支点与记忆代谢内核**，通过统一 `Worker` 契约热插拔调用外部成熟 `Harness + Model` 工具包。

---

## 2. 架构全景（三层分层）

```text
[ 层 1：个人主权资产层 ]   PersonalWiki（慢变真值态） + PersonalLog（不可变 WAL 流水） + Git
        │                  100% 纯文本、独立于任何模型与框架，长期永久演进
        ▼
[ 层 2：Praxis 微内核 ]    无会话流式记忆引擎（L0/L1/L2/L3） / 四路上下文装配 /
        │                  Log→L1 投影与蒸馏 / 安全硬护栏 / 异步调度与审批门
        ▼
[ 层 3：可插拔执行层 ]     统一 Ephemeral Worker 契约：
                           • 轻量内置子 Agent（深检索 / 蒸馏 / 红军对抗审查）
                           • 重型外部工具包（Coding CLI / Browser / 硬件仿真工具链）
```

---

## 3. 明确的非目标（Non-Goals / 反目标）

为防止架构膨胀与重点模糊，Praxis 显式拒绝以下方向：
- **不做大而全的 All-in-One 执行平台**：不自研重型代码编辑器、浏览器引擎或通用 SaaS 集成市场；
- **不养拟人化的常驻多角色子 Agent 团队**：拒绝角色扮演式多 Agent 开会内耗，专业角色统一通过临时 Worker（后台托管或前台直连）按需挂载、用完即毁；
- **不做黑盒向量数据库唯一存储**：任何 SQLite / 向量索引均只作为可随时销毁重建的派生缓存，事实源永远是纯文本（Markdown / JSONL）+ Git；
- **不做无上限滚动摘要**：拒绝靠单条无限长对话线程维持“常驻感”。

---

## 4. 方案文档索引

| 文档 | 核心内容 |
| :--- | :--- |
| [01-architecture.md](docs/01-architecture.md) | 顶层设计：Personal Agent 四对底层矛盾、三层异构架构、四路正交上下文装配、外紧内松安全包络 |
| [02-memory-and-log.md](docs/02-memory-and-log.md) | 流式记忆与 Log 引擎：无会话连续流 × 隐式 Epoch 轮换、分片 JSONL + ULID + Trust 分级、Log→L1 增量投影算子与双轨校准 |
| [03-harness-and-workers.md](docs/03-harness-and-workers.md) | 微内核与执行契约：Harness 六大子系统、Skill × 确定性脚本边界、双态 Ephemeral Worker、极简双线熔断与瓶颈诊断、个人回归 Eval |
| [04-roadmap-and-tradeoffs.md](docs/04-roadmap-and-tradeoffs.md) | 工程落地方针：内核自建 vs 基建借壳、现代 Python 技术栈选型、三阶段演进路线与待解硬骨头清单 |
| [05-implementation-plan.md](docs/05-implementation-plan.md) | 工程落地施工图：本地三域物理布局、源码模块边界、M1~M5 分阶段里程碑验收标准与 Windows 本地避坑清单 |
| [M1-M2-spec.md](docs/specs/M1-M2-spec.md) | M1 & M2 详细工程规格书：MiMo 接入、5 字段 LogEvent、FTS5 (`trigram`)、只读 WikiReader、原生异步 Projector/Reducer、`praxis` 交互主入口与 20 项测试矩阵 |
| [M3-M4-spec.md](docs/specs/M3-M4-spec.md) | M3 & M4 详细工程规格书：确定性审批门与污点追踪、Wiki 乐观锁补丁、两阶段离线蒸馏、双态 Worker、四级物理沙箱、零 PTY 归流与 22 项测试矩阵 |
