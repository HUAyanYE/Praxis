# 03. Harness 微内核与统一 Ephemeral Worker 契约

## 1. Harness 本质：面向概率型 CPU 的操作系统

跳出“提上限 vs 防失控”的表层二分，一个生产级 Agent Harness 必须覆盖六个正交运行时子系统：

1. **安全与权限硬护栏**：沙箱、OS 权限隔离、不可逆操作审批门、数据/控制流隔离（外紧内松）；
2. **ACI 阻抗匹配层（Agent-Computer Interface）**：面向 LLM 感知特性设计的工具原语、高信噪比报错裁剪、分页指针、Skill 渐进式披露（避免 Tool Bloat）；
3. **内存管理单元（MMU & GC）**：四路上下文装配、Epoch 轮换、KV-Cache 前缀稳定性工程、子进程上下文隔离；
4. **持久化调度与熔断器（Durable Execution）**：长任务状态落盘、断点续传、外部副作用幂等性、死循环检测与熔断；
5. **可观测与评估飞轮（Observability & Eval）**：全链路 Trajectory 记录、失败根因归因（模型 vs 上下文 vs 工具 vs 规则冲突）、回归评测集（防止修一个 Case 打坏十个）；
6. **算力与成本路由器**：按任务复杂度与风险等级动态路由模型规格，控制 Token 与延迟预算。

*(注：在 Praxis 三层架构中，重型垂直场景的 ACI 与执行沙箱外包给第 3 层专业工具包；Praxis 微内核自身保持极薄，重点只把 1/3/4/5/6 中与个人主控相关的核心做好。)*

---

## 2. 概率软编排（Skill）与确定性工具的精确边界

开放世界中的“成熟流程”几乎都是**半结构化**的——宏观骨架稳定，但输入提取、分支转移条件与异常兜底存在大量非形式化长尾。强行全代码化会带来极高的脆性与维护债；纯靠自由 Prompt 长链条调用又会遭遇级联可靠性衰减（$P = p^N$）与“每步 `200 OK` 但语义已跑偏”的静默漂移。

**工程收敛形态为夹心结构：`Skill（软编排外壳） + scripts/（确定性原子内核）`**：

| 维度 | 确定性工具 / 脚本（`scripts/`） | Skill 软编排（`SKILL.md`） |
| :--- | :--- | :--- |
| **适用范围** | 边界清晰、输入输出可形式化、要求 $p=1$ 零幻觉或高吞吐的原子操作（计算、Schema 校验、状态归约 Reducer、API 签名、批量转换、自动化测试） | 宏观流程编排、模糊意图澄清、跨步骤语义判断、环境漂移时的异常诊断与兜底、按上下文裁剪输出 |
| **核心价值** | 压缩概率步数 $N$、提供局部闭环确定性校验器（Verifier），打断 $p^N$ 衰减链 | 将 LLM 作为语义运行时解释器，提供抗环境变化的韧性，并以渐进式披露避免工具定义膨胀 |
| **演化成本** | 改动需编码与测试，适合稳定高频原语 | 自然语言即 DSL，人机共创零摩擦迭代 |

> **校验器瓶颈（The Verifier Bottleneck）**：确定性代码只有在“验证远比生成容易”的领域（代码/数学/硬件仿真）能把可靠性拉近 100%；在缺乏确定性 Verifier 的开放主观任务中，必须在关键决策分叉点保留极低频的**人工校验门（Human Checkpoint）**，用人的高阶判断力重置语义漂移。

---

## 3. 统一 `Ephemeral Worker` 契约：砍掉多角色常驻团队，保留 OS 进程原语

Praxis **拒绝**拟人化的常驻多角色子 Agent 群（避免传话耗散、人格分裂与官僚内耗），只保留单一常驻主控进程（PID 1）；但必须保留操作系统 `fork()` 意义上的**临时子进程（Ephemeral Worker）**，以解决单进程无法跨越的四个物理硬约束：

1. **上下文内存隔离（MMU）**：将多步深检索、几十次文件读取产生的脏噪音关在子进程内，跑完只交回一页高纯度结论，子内存当场销毁，保护主交互流 Epoch 不被撑爆；
2. **异步非阻塞执行**：耗时数分钟至数小时的后台任务绝不阻塞前台主交互流；
3. **安全沙箱与算力分级**：处理外部不可信网页/陌生仓库时关入无权访问 `00-Me/` 的低权限只读沙箱；简单批处理路由至廉价轻量模型；
4. **独立红军对抗复核**：派生剥离了前面对话顺从历史的干净子进程，只携待审方案与核心原则进行冷酷挑刺，打破主线程自我确认偏误。

### 两种运行态：后台托管（Detached） vs 前台直连交互（Interactive Attached）

为了兼顾异步托管与强探索性实时协作（消除主控层居中传话的延迟与信息耗散），`Ephemeral Worker` 统一支持两种运行态——同构于 **Linux 的前后台进程控制（`bg` / `fg` / `attach`）** 与 **Git 的短期特性分支 + Squash Merge**：

| 运行模式 | OS / Git 同构 | 交互链路与归流机制 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **后台托管态（`detached`）** | `bg` 后台进程 | 主控层下发 Spec → Worker 自主闭环执行 → 交付摘要写回 `L2 Log` 并在主 Epoch 尾部追加 `[State Delta]` → 销毁 | 边界清晰、验收明确、无需人工实时介入的任务（调研、批处理、后台测试、独立模块实现） |
| **前台直连态（`interactive_attached`）** | `fg` / `docker attach` + 短期分支 Squash Merge | 主控层装配最小启动包并拉起 Worker → **用户直接 Attach 进 Worker 交互**（主控层退居后台不传话，多轮调试噪音完全隔离在 Worker 内）→ 结束 / Detach / 超时触发 **Exit Hook 强制 Squash Merge 归流**进 `L2 Log` 与 `L1` → 销毁 | 高模糊度、长轮次、强探索或强绑定外部工具环境的任务（深度 Debug、重型代码重构、长程互动辅导） |

> **为什么 `interactive_attached` 不是变相复活“传统多会话”？**
> 传统多会话各自平级堆尸、记忆分裂永不合流；而交互式 Worker **带着主控层装配的最小主权上下文出生、过程噪音完全隔离、结束时必须经由 Exit Hook 强制压缩归流回唯一的 `L2 PersonalLog`**（且归流时仍严格区分用户亲口原话 `owner` 与 Worker 推演/外部内容 `derived` / `external_untrusted`），随即销毁，绝不形成第二条长期平行时间线。

### 三态交互形态的正交边界总表

砍掉冗余的流内人格切换后，整套体系只保留三种边界绝对正交的交互形态：

| 交互诉求 | 物理机制 | 隔离度 | 归流方式 |
| :--- | :--- | :--- | :--- |
| 日常连续沟通 / 全局统筹 / 轻量流程执行 | 主控流当前 Epoch（唯一 Base Kernel + 按需 `Skill`） | 唯一主干时间线 | 静默裂口 / 水位轮换 → `L2 Log` |
| 切换专业角色 / 长轮次强探索 / 绑项目现场 | 前台直连 `Interactive Attached Worker`（启动时可携带当前语境 `context_pack`） | 独立沙箱与内存 | 结束时 **Exit Hook Squash Merge** → `L2 Log` |
| 明确 Spec、可异步托管 | 后台托管 `Detached Worker` | 独立沙箱与内存 | 完成后自动写入 `L2 Log` + `[State Delta]` |

### 内部子 Agent 与外部专业工具包的大一统抽象

在 Praxis 主控层眼里，**轻量内置子 Agent**（本地深检索、离线蒸馏、红军复核）与**重型外部专业工具包**（成熟 Coding CLI、Browser Agent、硬件仿真工具链）共享同一套极简 `Worker` 契约：

```yaml
# Worker 调用契约（概念模型）
worker_invocation:
  task_id: "01JEX..."
  mode: "detached | interactive_attached"
  role_profile: "roles/code-auditor.md"   # 隔离专家角色直接挂载于 Worker 独立 System Prompt
  backend: "inhouse_subagent | external_coding_cli | external_browser | ..."
  sandbox_profile: "tool_readonly | worktree_native | container_isolated | host_gated"
  spec: "清晰的目标、硬约束与验收标准（最小信息暴露，严禁整包塞入 PersonalWiki）"
  context_pack: ["仅本次必需的最小片段或文件路径指针"]
  budget:
    est_tier: "M"                         # 粗估量级 S | M | L（用于套三档经验软水位 & 事后偏差排查）
    soft_pause_sec: 900                   # 软水位：触达仅挂起汇报进度，人工一键 extend 即可突破
    hard_ceiling_usd: 5.0                 # 无人值守防灾底线（只防睡着烧穿账单，人工在线可显式上调）

worker_return:
  status: "succeeded | failed | needs_human_decision | detached_completed"
  artifacts: ["git diff / 报告路径 / 测试日志路径"]
  summary: "结构化结论、关键决策与遗留风险（供 Exit Hook 归流 L2 Log）"
  transcript_ref: "transcripts/2026-12-07_w01.md"
  trust: "external_untrusted"             # ★ 外部/Worker 输出强制低信任标记（交互态用户原话单独标 owner）
```

### 四级物理沙箱隔离梯度（Sandbox Profiles）
不将沙箱绑定单一重型容器（避免与外部 CLI 原生沙箱嵌套冲突，也避免卡死串口/烧录器等硬件外设），按「是否执行任意代码 × 信任度」切分为四档明确原语：

| 档位 | 物理实现手段 | 适用场景 | 成本与边界 |
| :--- | :--- | :--- | :--- |
| **`tool_readonly`** | **无任意 Shell**：仅暴露受路径白名单约束的只读工具（`read_file`/`rg`），物理杜绝命令执行 | 全部轻量内置子 Agent（深检索 Wiki/Log、离线蒸馏、红军评审） | 0 毫秒、跨平台通用，零成本覆盖绝大多数内部脏活 |
| **`worktree_native`** | `git worktree` 独立分支保主干可逆 + 敏感凭证隔离 + **直接复用下层专业 Coding CLI 自带的 OS 沙箱** | 日常受信任个人代码库、开源项目研发与单测 | 秒级、零嵌套开销，不重复造内核沙箱轮子 |
| **`container_isolated`** | 无特权 Docker / WSL2 独立容器 + 仅挂载单 `worktree` + 默认断网或受控出口代理 | **执行不可信第三方代码**（陌生开源 PR 测试、未审计外部脚本） | 1~3 秒启动，物理隔绝宿主机 `PersonalWiki` 与敏感文件 |
| **`host_gated`** | **诚实直通宿主机硬件外设**，但强制收口为「预注册确定性脚本 + 高危写操作事前审批」 | 嵌入式硬件烧录、COM 串口调试、逻辑分析仪与本地驱动 | 0 延迟、不卡死硬件研发，拒绝自欺欺人的“假沙箱” |

### 主进程审批门存在形式与防二次注入（Policy Gatekeeper & Approval Queue）
审批门绝非 LLM 的自律提醒，也绝非阻塞主进程的同步弹窗，而是焊死在主进程工具路由最前端的**确定性中间件 + 非阻塞持久化票据队列**：

1. **确定性策略拦截器**：一切副作用动作与提权请求（写 `PersonalWiki`、JIT 提权、`git push`/外发、`host_gated` 烧录、预算 `extend`、或污点态下的任意写动作）物理上必须穿过它；基于 `(action_type, target_resource, tainted_flag)` 毫秒级判定 `ALLOW / DENY / REQUIRE_APPROVAL`。
2. **污点追踪防二次注入（Confused Deputy）**：主控层将一切外部输入与 `worker_return` 标记为 `trust: external_untrusted`；上下文一旦混入不可信数据即置位 `tainted = true`，拦截器自动锁死高危写与外发动作强制转 `REQUIRE_APPROVAL`。
3. **非阻塞挂起与哈希锁票据（`.state/approvals.json`）**：
   - 拦截后发起方 Worker 立即进入 `SUSPENDED_WAITING_APPROVAL` 挂起态（释放资源并**暂停 `active_sec` 计时**），主进程完全不阻塞；
   - 生成持久化待审票据，强制包含 **`expires_at`**（超时自动作废防陈年误点）、**`tainted`**（污点红标警示防注入）与 **`payload_hash`**（参数/Diff SHA-256 指纹锁，防批准后被篡改 TOCTOU）：

```json
{
  "approval_id": "apr_01JEX...",
  "task_id": "01JEX...",
  "expires_at": "2026-12-07T16:05:00+08:00",
  "action_type": "wiki_apply_patch | jit_escalate | host_cmd | budget_extend | external_io",
  "tainted": false,
  "payload_hash": "sha256:9f86d0...",
  "preview": "精确命令或完整 Diff 预览",
  "reason": "发起该动作的具体理由"
}
```

4. **分级触达与闭环审计**：
   - **前台直连态**：就地立即呈现 `preview` 与 `tainted` 状态，秒批秒恢复；
   - **后台托管态**：遵守注意力防火墙不打断专注，静默排入队列并向主 Epoch 尾部追加 `[State Delta: +1 pending approval]`，待用户空闲批量批复；
   - **批准**：校验未过期且 `payload_hash` 一致后由确定性代码直接执行（或签发单次能力令牌），唤醒 Worker 并向 `PersonalLog` 记 `system_audit`；**驳回**：带理由退回 Worker 并记入 `PersonalLog`（自然沉淀为 `Personal Eval` 负样本）。

---

## 4. 极简双线熔断与离线瓶颈诊断

摒弃固定超时 `SIGKILL`（易误杀收尾长任务），也主动拒绝高维护债的在线动态分位数与黑盒里程碑跟踪（个人小样本遇模型换代必陷冷启动死循环、重尾任务爱误报、外部 CLI 不原生兼容），采用**约 20 行确定性代码即可落地的极简闭环**：

### 4.1 独立运行度量表（与 `PersonalLog` 物理分离）
高频执行度量不污染 `PersonalLog` 语义流水，由 Exit Hook 确定性自动追加至微内核独立文件 `telemetry/runs.jsonl`，仅通过 `task_id` 与 `PersonalLog` 关联：

```json
{
  "task_id": "01JEX...",
  "ts": "2026-12-07T03:35:00+08:00",
  "backend": "external_coding_cli",
  "model": "gemini-4-neon",
  "est_tier": "M",                 // 派发时粗估量级：S | M | L
  "active_sec": 620,               // ★ 仅计有效执行耗时（剔除人工审批挂起等待时长）
  "cost_usd": 0.42,
  "outcome": "succeeded"           // succeeded | paused_resumed | aborted_loop
}
```

### 4.2 运行时极简双线保护（可突破、零冷启动、100% 兼容黑盒 CLI）
- **软挂起求援（`soft_pause`）**：仅按粗略 `S / M / L` 套用三档经验参考水位（如 `5 / 15 / 30 min`）。到点绝不 `SIGKILL`，而是暂停并汇报进度，由用户一键 `extend` 续命或止损；
- **防灾硬底线（`hard_ceiling`）**：设一个宽到正常交互碰不到的单次金额/时长上限，只防无人值守时慢渗漏烧穿账单；“硬”只对自主后台进程生效，人工在线或显式 `resume` 时可直接上调突破；
- **确定性零进展检测**：不数机械报错次数，仅当连续多轮无文件/状态变化且重复发起高度雷同调用时挂起告警。

### 4.3 周度离线 Top-N 异常瓶颈诊断（零在线复杂度）
不拿度量表反向驱动在线调度，只在每周慢轨复盘时跑一条轻量确定性脚本：
- 按 `active_sec` / `cost_usd` 倒排捞出本周 **最慢/最贵的 Top 3 任务**，以及**明显违背粗估量级（如 `est_tier: S` 却耗时异常）或触发 `aborted_loop` 的样本**；
- 顺 `task_id` 关联回 `PersonalLog` 摘要，直接在周报末尾暴露值得下沉为确定性脚本的 ACI 瓶颈或缺失的项目索引。

---

## 5. 个人回归评测（Personal Golden Eval）与 Prompt 删减实验

为防止调 Harness 沦为“修好 1 个 Case、悄悄打坏 10 个 Case”的玄学炼丹，同时支撑「内松」的定期去技术债清理，Praxis 建立轻量化个人回归集（15~30 条真实高价值用例起步）：

### 5.1 用例来源与结构（Bug-driven，拒绝凭空编题）
1. **历史真实打回样本**：每次用户打回或纠偏 AI 输出时，冻结当时的 `输入快照 + 被打回 Bad 锚点 + 返工满意 Good 锚点 + 打回理由` 为一条 YAML 用例；
2. **微内核核心算子边界样本**：针对 `Log → L1` 投影、实体对齐、污点防注入各保留 3~5 条固定边界样本。

### 5.2 三层判卷器（Graders）
| 层级 | 覆盖对象 | 判卷机制 |
| :--- | :--- | :--- |
| **Tier 1：确定性代码断言** | 投影不丢状态、证据锚点校验、污点防注入、Schema 格式 | 纯代码单测（零成本、100% 确定性） |
| **Tier 2：锚定式成对盲测（Pairwise Judge）** | 知识沉淀深度、架构拆解、反迎合纠偏、表达品味 | 匿名打乱新旧输出 A/B，附带个人历史 `bad_anchor` / `good_anchor` 与 Checklist 交由独立强模型二选一裁决（禁止绝对打分） |
| **Tier 3：极速人工盲审** | 基座换代或 Tier 2 出现平局/分歧的少数用例 | 用户花 5 分钟盲看 3~5 组 Diff 最终拍板 |

### 5.3 Prompt 删减消融实验（Ablation Test）
- **写入标签**：凡是写进 Skill / Prompt 的过程级临时约束，强制附注 `workaround_for: <模型版本 + 所补具体毛病>`，以区别于跨模型永久有效的终态红线；
- **两类正交触发器**：
  1. **基座模型换代**：底层模型升级或切换时，按 `workaround_for` 标签精准捞出旧模型补丁批量跑消融；
  2. **显式摩擦信号**：日常交互中用户明确打断/绕过某条流程，或周度异常高耗任务直接暴露出某条显性机械步骤的冗余开销时，针对该条定向跑消融。
- **裁决线**：删除待审规则后在同批 Golden 用例上对比 Baseline，凡 **Tier 1 硬断言 0 回归且 Tier 2/3 胜率 ≥ 50%** 的旧过程规则，立刻永久删除。
