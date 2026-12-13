# Praxis M5 详细工程规格书（Engineering Specification）

- **状态**：Approved v2（已与用户对齐架构红线，开始按 M5a → M5b → M5c 分批实施）
- **前置依赖**：M1–M4 + 全生命周期加固与 Docker 剥离已交付并全量验收（commit `7e1ffd7`，68/68 tests、`ruff` / `pyright` strict 全绿，WSL `mimocode` 实测闭环）。
- **核心目标**：在**严守无状态单一连续主交互流**、**事前审批门主权原则**与**内核/适配器正交解耦**的前提下，补齐四大闭环：
  1. **M5a（外部 Worker 能力注册、精准授权、无状态派发与 Worktree 交付闭环）**：
     - 严格切分「内核共性注册/策略契约」与「具体 CLI 适配器（`GenericCliAdapter` / `MiMoCodeAdapter`）」；
     - 准入注册 + 版本号挂钩的周期复验 + 细粒度权限编译（彻底废除 `normal/pure` 一刀切）+ 外部 Worker 派发前/运行中 JIT 提权审批闭环；
     - 持久静态领域策略表（`~/.praxis/spaces.toml` + 最保守 `default` 兜底）+ 无状态 `Dispatcher` + Worktree 验收/原地续改/无损合入闭环（`worktree list/diff/followup/merge`）。
  2. **M5b（审批门驱动的分域 Skill 自进化与 Curator 生命周期）**：
     - 吸收 Hermes `curator` 4 大精华（`provenance`、`pin`/`lock`、`.archive/` 软归档永不自动删、`ledger.jsonl` + 快照一键 `rollback`）；
     - 原子多文件 `skill_apply_patch`（一次审批同步完成 `SKILL.md` 与 Role 绑定）+ `scope: space:<name>` 自动按域装配（不污染通用 Role）；
     - 显式 `/learn [task_id]` + 离线 `distill` 涌现与退场提案，严禁自生成任何可执行脚本。
  3. **M5c（Personal Golden Eval 回归与消融引擎）**：
     - 零摩擦采集飞轮：`praxis eval capture <approval_id>` 直接从真实 `/revise`（天然具备 `bad_anchor` + `rubric` + `good_anchor`）与 `/reject` 沉淀 Golden Case；
     - Tier 1 确定性硬断言 + Tier 2 位置互换防偏置成对盲测 + `--ablate` 量化评估 Skill ROI 与旧模型 `workaround_for` 补丁。
- **明确非目标（延后至阶段 2 按需启动）**：
  - 7×24 `asyncio` 常驻守护进程（`daemon/loop.py`）：遵循 [05-implementation-plan.md](../05-implementation-plan.md)，待 M1–M5 日常稳定运行后再按真实痛点抽离；
  - 跨设备自动同步与有状态的全局会话模态切换（绝不引入 `current_space` 粘滞状态）。

---

## 1. 全链路端到端架构总览

```mermaid
flowchart TD
    User["用户自然语言 / 斜杠命令"] --> Main["主交互流 ChatEngine (永远无状态连续流)\n00-Me + L1 + Capability Card + Spaces 索引"]

    Main -->|"只读轻量任务"| Sub["自研子 Worker (inhouse_subagent)\n自适应 Skill + JIT Lease"]
    Main -->|"重型/外部生态任务"| Disp["无状态 Dispatcher (路由决策器)\n只读查 spaces.toml (未命中落 default) + Manifest"]

    Disp -->|"策略内派发: 确定性回调确认 DispatchPlan"| Runner["WorkerRunner (确定性执行层)"]
    Disp -->|"超界能力: 入队 jit_escalate 审批"| Gate["ApprovalQueue (SHA-256 锁 + TTL + tainted)"]
    Gate -->|"签发单任务限时 CapabilityLease"| Runner

    Runner -->|"调用 Adapter.compile_worktree_policy()"| Adapter["BackendAdapter (Generic / MiMoCode)"]
    Adapter --> Ext["外部 Worker 隔离 Worktree"]
    Ext -.->|"运行中受阻: 协议文件或拒权流事件\n存断点 + 入队 jit_escalate -> approve -> resume"| Gate

    Ext --> Landing["Worktree 交付闭环\n/diff -> /followup (原 worktree 续改) -> /merge (预检合入)"]
    Ext --> Exit["Exit Hook 归流\nPersonalLog (含 space) + telemetry/runs.jsonl"]
    Sub --> Exit

    Exit --> Curator["离线 Distiller + Skill Curator + /learn"]
    Eval["Personal Eval (Tier 1 + Tier 2 消融)\n+ /capture-eval 从 /revise 沉淀 Case"] --> Curator
    Curator -->|"原子多文件 skill_apply_patch"| Gate
    Gate --> Assets["~/.praxis/skills/ (provenance/pin/lock/.archive/ledger)"]
```

---

## 2. Pillar A：外部 Worker 能力注册、适配器分层与提权审批

### 2.1 严格切分：内核共性契约 vs 具体 CLI 适配器

Praxis 内核（`registry.py`、`dispatcher.py`、`runner.py`、`approvals.py`）**严禁硬编码任何具体外部 CLI 的命令名、JSON 事件结构或私有配置文件名**。所有外部 Worker 统一通过以下两层解耦：

#### A. 内核共性层（Backend-Agnostic Core，100% 跨外部 CLI 通用）

1. **统一注册档案（`~/.praxis/backends/<name>.manifest.json`，`src/praxis/schemas/backend_manifest.py`）**：
   ```python
   CapabilityTier = Literal[
       "local_dev",         # 本地工程与工具链
       "artifact_gen",      # 文档与媒体生成（docx/pptx/xlsx/pdf 等）
       "web_browser",       # 公网检索与浏览器自动化（含不可信网页输入，会触发 taint！）
       "external_account",  # 高危个人账号/外发副作用（IM/邮件/日历/私人账号）
       "unknown",           # 未命中已知规则的新增技能（默认保守拦截）
   ]
   EnforcementLevel = Literal[
       "native_worktree_policy",  # 支持 worktree 级原生白名单权限覆写
       "advisory_only",           # 仅支持 Prompt/环境变量清洗，无法细粒度关停宿主机插件
   ]

   class DiscoveredSkill(BaseModel):
       model_config = ConfigDict(extra="forbid", frozen=True)
       name: str
       description: str = Field(max_length=240)
       location: str = ""
       bundled: bool = False
       tier: CapabilityTier

   class DiscoveredAgent(BaseModel):
       model_config = ConfigDict(extra="forbid", frozen=True)
       name: str
       mode: str = "primary"
       summary: str = Field(max_length=240)

   class BackendCapabilityManifest(BaseModel):
       model_config = ConfigDict(extra="forbid", frozen=True)
       backend: str
       adapter: str                             # 如 "mimocode" | "generic"
       registered_at: datetime
       verified_at: datetime
       cli_version: str = ""
       enforcement_level: EnforcementLevel
       agents: list[DiscoveredAgent] = Field(default_factory=list)
       skills: list[DiscoveredSkill] = Field(default_factory=list)

   class ManifestVerificationResult(BaseModel):
       model_config = ConfigDict(extra="forbid", frozen=True)
       backend: str
       previous_version: str
       current_version: str
       version_changed: bool
       reprobed: bool
       probe_error: str | None = None           # 探测失败时保留旧档案，绝不覆盖破坏
       added_skills: list[str] = Field(default_factory=list)
       removed_skills: list[str] = Field(default_factory=list)
       new_high_risk_skills: list[str] = Field(default_factory=list)
   ```

2. **统一策略与强制等级门禁（Fail-Closed）**：
   ```python
   class WorkerCapabilityPolicy(BaseModel):
       model_config = ConfigDict(extra="forbid", frozen=True)
       allow_tiers: list[CapabilityTier] = Field(default_factory=lambda: ["local_dev"])
       allow_skills: list[str] = Field(default_factory=list)
       deny_skills: list[str] = Field(default_factory=lambda: ["lark-*", "weread*", "*mail*"])
   ```
   - 若某外部 Backend 的 `enforcement_level == "advisory_only"`，而当前 `Space`（或 `default`）策略要求封禁该 Backend 注册表中的 `external_account` / `unknown` 能力：
     - **严禁静默降级为无隔离裸跑**；内核硬拦截，要求经 `ApprovalQueue` 显式审批豁免（或换用支持原生权限覆写的 Backend / 专门注册的隔离容器 Worker）。

3. **统一准入注册 + 版本挂钩周期复验（`src/praxis/workers/registry.py`）**：
   - **首次准入注册（`praxis backend register <name>`）**：调用 `adapter.probe_capabilities()` 生成注册档案，应用内核共性风险分桶规则（`external_account` / `artifact_gen` / `web_browser` / `local_dev` / `unknown`），打印准入清单并落盘。
   - **日常运行零探测**：主控启动与每次派发直接毫秒级只读加载档案，绝不阻塞在子进程探测上。
   - **版本号挂钩 + 周期复验（`praxis backend verify [name]` + 挂载于离线 `praxis distill`）**：
     - 先调 `adapter.probe_version()`；仅当 **`cli_version` 变更** 或距上次 `verified_at` 超过 `verify_interval_days`（默认 7 天）时才执行全量重测；
     - 若探针失败/超时，记录 `probe_error` 并**保留上次有效档案绝不覆盖**；
     - 复验只更新注册表并输出结构化变更 Diff，**绝不自动修改 `spaces.toml` 白名单**。
   - **主控 Capability Card**：在 `pack_main_epoch_prefix()` 中注入每个已注册后端的精炼摘要（≤ 10 行：版本、强制等级、各 Tier 可用代表技能、默认受限高危项）。

4. **统一适配器协议（`ExternalBackendAdapter` Protocol，`src/praxis/workers/adapters/base.py`）**：
   ```python
   class CompiledEnforcement(BaseModel):
       model_config = ConfigDict(extra="forbid", frozen=True)
       enforcement_level: EnforcementLevel
       managed_files: list[str] = Field(default_factory=list)        # 写入 info/exclude 的相对路径
       integrity_hashes: dict[str, str] = Field(default_factory=dict) # 退出前防篡改 SHA-256 校验表
       allowed_skills: list[str] = Field(default_factory=list)
       denied_skills: list[str] = Field(default_factory=list)
   ```
   所有外部 Backend Adapter 实现同一套 4 方法协议：
   - `probe_version() -> str`
   - `probe_capabilities(now) -> BackendCapabilityManifest`
   - `compile_worktree_policy(worktree_path, policy, manifest, praxis_skills, leased_skills) -> CompiledEnforcement`
   - `detect_permission_denials(transcript_text) -> list[str]`

#### B. 具体适配器实现层（Adapter Plugins，`src/praxis/workers/adapters/`）

| 维度 | `GenericCliAdapter`（共性兜底，零代码接入任意新 CLI） | `MiMoCodeAdapter`（`mimocode` 特有便捷实现） |
|---|---|---|
| **配置标识** | `adapter = "generic"`（默认） | `adapter = "mimocode"` |
| **版本探查** | 执行 `version_args`（默认 `["--version"]`） | 执行 `wsl.exe .../mimo --version` |
| **能力建档** | 读取 `config.toml` 中手工声明的 `declared_skills` / `declared_agents`（`static_declared`） | 调用原生 `mimo debug skill` + `mimo debug agent <name>` 自动解析完整 JSON 能力表 |
| **细粒度权限落地** | `enforcement_level = "advisory_only"`（无法细粒度关闭宿主机全局插件，触发内核 Fail-Closed 护栏） | `enforcement_level = "native_worktree_policy"`：编译 worktree 根 `mimocode.json`（已实测验证原生生效） |
| **Skill 挂载方式** | 通用 `.praxis_skills/<name>/SKILL.md` | 原生扫描目录 `.agents/skills/praxis-<name>/SKILL.md` |
| **拒权流检测** | 通用权限错误模式扫描 | 解析 `mimocode` JSON 流中的 `skill` / `external_directory` 拒权事件 |

#### `MiMoCodeAdapter` 的 `mimocode.json` 编译细节（已通过 WSL 实测验证）
- 对 `permission.skill`：先写 `"*": "deny"`，仅放行策略命中的 `allow_tiers`/`allow_skills`、本次有效 `CapabilityLease` 放行的 `external_skill`、以及 `praxis-*` 技能，再将未豁免的 `deny_skills` 置后为 `"deny"`；
- 对 `permission.external_directory`：将未放行技能的真实 `location` 父目录设为 `"deny"`；
- 对 `permission.edit`：显式拒绝编辑 `mimocode.json`、`.praxis_context.md` 与 `.agents/skills/praxis-*`；
- 若目标仓库本身已存在被 Git 追踪的 `mimocode.json`：严禁直接覆盖污染仓库 diff（报错提示或要求显式配置处理）；新建的 `mimocode.json` 纳入 `.git/info/exclude` 并在 `CompiledEnforcement.integrity_hashes` 登记 SHA-256，退出前复核若被篡改直接判 `failed` + 写入 `system_audit` 告警。

#### 诚实的安全边界分层与微内核瘦身红线（绝不制造虚假安全感）
- **`worktree_native` + `native_worktree_policy`（如 `mimocode.json` + 退出前哈希校验）**：适用于**可信代码库**，可有效拦截正常模型误调高危外部账号技能与误改 Praxis 元数据；但因为 `build` 姿态拥有 `bash` 工具，**不能**对抗蓄意越权的恶意代码通过 shell 绕过宿主机文件。
- **永不进内核 → 一律注册为外部 Worker 的重型能力红线**：
  - **容器强隔离沙箱**（Docker / Podman / Firecracker）：不内置于 Praxis 内核；需要强对抗执行时注册专门外部容器 Worker；
  - **无头浏览器与网页自动化**（Playwright / Puppeteer / Chromium）：内核 `web_readonly` 永止于静态 HTTP 文本与搜索 API，动态渲染/浏览器交互一律交外部 Worker（`web_browser` 分级 + 强制标污点）；
  - **本地向量库与 Embedding 模型**（PyTorch / ONNX / Chroma / Qdrant）：内核仅保留标准库 SQLite FTS5，超大规模语义检索交外部 RAG Worker；
  - **多模态与重型文档转换**（OCR / Whisper / FFmpeg / LibreOffice / Pandoc）：一律交外部 Worker（`artifact_gen` 分级）；
  - **外部 SaaS / IM / 常驻 MCP 桥接**（飞书 / 邮件 / 日历等）：一律交外部 Worker（`external_account` 分级 + `jit_escalate` 审批门）；
  - **7×24 常驻调度守护进程**：优先复用 OS 原生计划任务调用 CLI。

---

### 2.2 外部 Worker 提权审批机制（Pre-Dispatch + Mid-Run + 污点联动）

外部 Worker 与自研子 Worker **共用同一套 `ApprovalQueue (jit_escalate)` + `CapabilityLeaseStore` + `CheckpointStore`**，严禁任何静默扩权：

1. **租约与票据扩展**（`src/praxis/schemas/approval.py` & `src/praxis/gatekeeper/leases.py`）：
   - `RequestedCapability` 新增 `"external_skill"`；
   - `JitEscalateActionPayload` 与 `CapabilityLease` 新增 `target_skills: list[str]`（拒绝通配 `"*"`，精确锁定单次放行的技能名，如 `["lark-doc"]`）。
2. **污点传播铁律（防 Lethal Trifecta）**：
   - 若本次任务放行了任何 `web_browser` 级技能（接触不可信公网），或主会话已处于 `tainted=True`，该任务发起的任何 `jit_escalate`（特别是 `external_account` / `host_script`）**强制标红 `tainted=True`**，在审批卡片醒目警示“本次执行接触过不可信公网输入，严防提示注入诱导外发”。
3. **路径 1 — 派发前单次临时提权**：
   - 请求超出当前 `Space`（或 `default`）白名单的外部技能时，**不修改 `spaces.toml`**，直接入队 `jit_escalate` 票据并存断点；经 `/approve <id>` 签发单任务限时租约后，仅对该 worktree 的权限文件临时放行；任务结束 `finally:` 立刻吊销租约。
4. **路径 2 — 运行中受阻提权续跑（双保险检测）**：
   - **协作协议**：Charter 告知外部 Worker 若因权限受阻应写入 `.praxis_escalation_request.json`（进 `.git/info/exclude`）后退出；
   - **流事件兜底**：即使外部模型未按协议写文件，`WorkerRunner` 退出时仍调用 `adapter.detect_permission_denials(transcript)` 捕获确定性拒权事件，识别被拒技能名；
   - 命中任一渠道即自动保存断点至 `CheckpointStore`、入队 `jit_escalate` 票据并返回 `status="paused"`；用户 `/approve <id>` 后执行 `/resume <task_id>`，核验租约有效 → 删申请文件 → **重新编译 worktree 权限文件** → 原地续跑，结束后立即吊销租约。

---

## 3. Pillar B：持久领域表（`spaces.toml`）、无状态 `Dispatcher` 与 Worktree 交付闭环

### 3.1 持久静态领域策略表（`~/.praxis/spaces.toml`）

- **主交互流永远无状态**：无 `current_space` 全局模态开关；`~/.praxis/spaces.toml` 是准静态持久表，派活时仅只读查表；未命中任何登记域时零摩擦回落最保守 `[default]` 策略（只开 `local_dev` + `global` Skill，封禁 `external_account`/`unknown`，不写垃圾条目）。

```toml
[default]
description = "未登记仓库/临时任务的全局最保守兜底策略"
skill_scopes = ["global"]
[default.worker_policy]
allow_tiers = ["local_dev"]
allow_skills = []
deny_skills = ["lark-*", "weread*", "*mail*"]

[spaces.praxis]
description = "Praxis 个人 Agent 微内核研发域"
repo = "D:/LocalRepository/Praxis"
wiki_scope = ["10-Topics/personal-agent/"]
default_backend = "mimocode"
skill_scopes = ["global", "space:praxis"]
archived = false
[spaces.praxis.worker_policy]
allow_tiers = ["local_dev", "artifact_gen"]
allow_skills = ["playwright"]
deny_skills = ["lark-*", "weread*"]
```

- **确定性查表优先级**：显式 `--space` > 显式 `--repo` 路径反查（含子目录） > Dispatcher 语义提名且存在于表中 > 回落 `[default]`。
- **元数据打标**：`WorkerOutcomePayload` 与 `RunMetric` 新增可选字段 `space: str | None = None`（向后兼容旧记录）。

### 3.2 无状态派发决策引擎（`src/praxis/workers/dispatcher.py`）

```python
class DispatchPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    target_space: str | None = None
    backend: str                             # "inhouse_subagent" 或外部已注册 backend
    mode: WorkerMode
    sandbox_profile: SandboxProfile
    role_profile: str
    skills: list[str] = Field(default_factory=list)        # global 角色技能 + 命中 space 专属技能
    target_repo: Path | None = None
    est_tier: SizeTier = "M"
    allowed_external_skills: list[str] = Field(default_factory=list)
    denied_external_skills: list[str] = Field(default_factory=list)
    elevation_required_skills: list[str] = Field(default_factory=list)  # 超出策略需走 jit_escalate
    rationale: str = Field(min_length=1, max_length=600)
    requires_user_confirmation: bool = True
```

- **分域 Skill 自动装配（不污染通用 Role）**：通用 `roles/software-engineer.md` 只绑 `scope: global` 技能；所有 `scope: space:<name>` 且未归档的技能由 `Dispatcher` 在命中该 `space` 时自动装入 `DispatchPlan.skills`（设单次上限如 8 个防膨胀）。
- **确定性派发确认闸门（防 LLM 口头转述篡改）**：主控工具 `plan_worker_dispatch` 产出 `DispatchPlan` 后，由 `ChatEngine` / 交互层确定性代码直接拦截渲染摘要卡片并向用户确认 `[y/N]`（若 `elevation_required_skills` 非空则强制先入队 `ApprovalQueue(jit_escalate)`），确认后由 Python 确定性代码直接驱动 `WorkerRunner.run()`，绝不交由 LLM 二次拼参。

### 3.3 Worktree 成果交付闭环与并发文件锁（补齐 M4→M5 断层）

解决“外部 Worker 干完活还要用户手工切目录 merge”的交互断点，交互作为一等公民：
- **CLI / 对话命令**：
  - `praxis worktree list` / `/worktrees`：列出所有未回收的 worktree 任务（`task_id`、源仓库、分支名、改动文件数、任务状态）；
  - `praxis worktree diff <task_id>` / `/diff <task_id>`：分页/高亮展示该 worktree 相对基线的完整 `git diff` 与测试结果摘要；
  - `praxis worktree followup <task_id> <补充要求>` / `/followup <task_id> <补充要求>`：在**原 worktree 与原分支上继续派发外部 Worker 修订**（复用进度，绝不重开空分支）；
  - `praxis worktree merge <task_id>` / `/merge <task_id>`：
    1. 确定性预检目标源仓库主工作区是否干净（脏工作区硬拒绝合入）；
    2. 执行无损冲突预检（`git merge-tree` / `--no-commit --no-ff`），**一旦检测到冲突立即中止回滚，绝不弄脏主工作区**，并提示可 `/followup` 让 Worker rebase/解冲突；
    3. 无冲突经用户确认后合入主分支，记 `system_audit` 审计日志，并自动清理该 worktree 与临时分支 `praxis/<task_id>`。
- **跨平台并发文件锁**（直接复用已在 `src/praxis/storage/atomic.py` 实现的 `file_lock()`）：覆盖共享 `<git-common-dir>/info/exclude`、`approvals.json`、`leases.json`、`paused-tasks.json`、注册档案与 `skills/ledger.jsonl`，防止多 Worker 并发写覆盖。

---

## 4. Pillar C：吸收 Hermes Curator 精华的分域 Skill 自进化体系

### 4.1 Skill 元数据与主权保护（扩展 `src/praxis/workers/skills.py`）

```yaml
---
name: windows-wsl-interop
description: Windows 与 WSL 跨界调用 CLI 的路径、引号与编码避坑清单
provenance: distilled          # builtin | user | distilled（缺省按 user，Curator 绝不碰 builtin/user）
status: trial                  # trial | active（Tier 1 局部自治默认 trial，试跑验证后经审批晋升 active）
scope: space:praxis            # global | space:<name>（默认 global）
contains_private_data: false
pinned: false                  # true 时永不因闲置触发归档
locked: false                  # true 时禁止 AI 提出或执行任何修订/合并/归档
workaround_for: null           # 可选：标记旧模型补丁标签，供 Eval 消融淘汰
evidence_refs:
  - 01M99...
---
```

### 4.2 三层治理边界（高可信自治 vs 必须人拍板）+ Hermes Curator 精华

不假定用户脑中时刻掌握全套 Skill，按**信任源、影响半径、主权归属与变更性质**切分三层：

- **Tier 0（物理硬禁止）**：严禁自生成任何可执行脚本（`.py`/`.sh`/`.ps1`/`scripts/*`）或非 `.md` 文件；严禁修改/归档 `builtin`、`user` 或 `locked: true` 技能；永不自动真删除（仅软归档至 `.archive/`）。
- **Tier 1（高可信自治落地 + 快照账本 + 事后简报 + 一键回滚，无需事前审批）**：
  - 必须同时满足：`tainted == false`（零外部不可信输入）、仅限 `provenance: distilled` 且未 `locked`、不碰 `roles/*.md` 与 `global`、不降低 `contains_private_data`、无规则冲突；
  - 包含两类动作：
    1. **确定性软退场（0 LLM）**：未绑定全局 Role 的 `distilled` 技能闲置超 `archive_after_days`（且非 `pinned`）或遥测 ≥ 3 次且失败/熔断率 ≥ 60%，直接拍快照移入 `~/.praxis/skills/.archive/<name>/` 并事后简报；
    2. **洁净局部试用沉淀（Option A）**：洁净会话 `/learn` 或离线 Curator（≥ 2 信号且 ≥ 1 `owner` 信号）产出的 `scope: space:<name>` 技能，在单空间 `trial` 上限（默认 3 个）内直接以 `status: trial` 落盘，启动横幅与 `distill` 简报明确播报并附一键回滚 ID。
- **Tier 2（必须用户拍板，否则绝不落地 → `ApprovalQueue` + `/revise`）**：
  - 任一条件触发即强制拦截审批：携带污点（`tainted == true`，如来自外部 Worker/公网）、涉及 `scope: global` 或修改 `roles/*.md`（含解绑已绑定 Role 的退场技能）、`trial → active` 实战达标晋升（遥测 ≥ 3 次且成功率 ≥ 80%）、隐私标记降级（`true → false`）、存在规则冲突、或超出单空间 `trial` 上限。
- **保护锁与一键回滚**：`praxis skill pin/unpin <name>`、`praxis skill lock/unlock <name>`、`praxis skill restore <name>`、`praxis skill ledger` 与 `praxis skill rollback <entry_id>`（所有 Tier 1 与 Tier 2 变更落盘前均自动保存快照至 `~/.praxis/skills/.snapshots/<ulid>/` 并记入 `ledger.jsonl`）。

### 4.3 原子多文件 `skill_apply_patch`（复用 `ApprovalQueue` + `/revise`）

一次审批票据支持原子包含多个声明式文件变更（如同时创建 `skills/<name>/SKILL.md` + 绑定到 `roles/<role>.md`，彻底消灭孤儿 Skill）：

```python
class CompiledSkillFileOp(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    op: Literal["create", "modify", "archive", "restore"]
    target_rel_path: str                     # 限 skills/<name>/SKILL.md, skills/<name>/references/*.md, roles/<role>.md
    base_sha256: str | None = None
    new_content: str | None = None
    unified_diff: str

class SkillPatchActionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    kind: Literal["skill_apply_patch"] = "skill_apply_patch"
    skill_name: str
    scope: str = "global"
    ops: list[CompiledSkillFileOp] = Field(min_length=1, max_length=6)
    evidence_ids: list[str] = Field(default_factory=list)
```

- **双触发入口**：
  - 即时沉淀：`/learn [task_id] [补充提示]` / `praxis skill learn`（读取当前 Epoch 或 `task_id` 的 `transcript_ref` + `git diff` + 纠偏反馈）；
  - 离线涌现与退场：挂载于 `praxis distill` / `praxis skill curate`（同类纠偏/熔断 **≥ 2 次** 才提炼新 Skill，严禁单次 `external_untrusted` 输出直接沉淀；基于 `TelemetryStore` 识别闲置/重叠/负向 `distilled` 技能发起软归档提案）。

---

## 5. Pillar D：Personal Golden Eval 与零摩擦沉淀飞轮（`src/praxis/eval/`）

### 5.1 零摩擦 Golden Case 采集飞轮（防 Eval 沦为手工摆设）
- **核心洞察**：你在日常使用中每次执行 `/revise <approval_id> <批注>` 并最终 `/approve`，系统已经天然掌握了 **原草案（`bad_anchor`）+ 你的修订批注（`rubric`）+ 你批准的定稿（`good_anchor`）**；每次 `/reject <id> <理由>` 也沉淀了精确的负样本。
- 新增 **`praxis eval capture <approval_id>`**（对话内 `/capture-eval <id>`）：一键把该次真实修订/打回固化为 `evals/cases/<id>.yaml` 与冻结快照 `evals/fixtures/`，零手工编假题。

### 5.2 两层判卷与消融对比
1. **Tier 1 确定性硬断言（`eval/runner.py`，0 LLM 成本）**：覆盖 L1 Reducer、Policy 污点门禁、Adapter 权限编译输出（如 `mimocode.json` allow/deny 精确性）、Dispatcher 路由与 `default` 兜底、Skill 隐私与脚本拦截、Worktree 冲突预检。
2. **Tier 2 匿名位置互换 A/B 成对盲测（`eval/pairwise_judge.py`）**：对基线 A 与候选 B 运行 `(A, B)` + `(B, A)` 双跑消除位置偏置，附带 `good_anchor` / `bad_anchor` 锚定品味，双次一致才计胜出。
3. **Skill ROI 与旧补丁消融（`praxis eval --ablate <skill_or_tag>`）**：剥离目标 Skill 或 `workaround_for == <tag>` 规则重跑相关 Golden Cases，并叠加 `TelemetryStore` 启用前后真实成功率/耗时统计；确认无退化或更优时输出量化归档建议，直接衔接 Pillar C 软归档。

---

## 6. 新增 / 扩展 CLI 与主交互流命令总览

| 入口 | 命令 | 职责 |
|---|---|---|
| CLI | `praxis backend list` / `register <name>` / `verify [name]` | 查看、准入建档、按版本号/周期复验外部 Worker 能力档案 |
| CLI | `praxis spaces` | 查看 `~/.praxis/spaces.toml` 持久领域策略与默认兜底 |
| CLI | `praxis worktree list` / `diff <id>` / `followup <id> <spec>` / `merge <id>` | 隔离 Worktree 完整交付闭环（审阅、原地续改、预检合入） |
| CLI | `praxis skill learn` / `curate` / `pin` / `lock` / `restore` / `ledger` / `rollback <id>` | 分域 Skill 自进化、保护锁、软归档还原与审计回滚 |
| CLI | `praxis eval [--tier 1|2] [--ablate <tag>]` / `praxis eval capture <approval_id>` | 运行 Personal Golden 回归/消融评测与从真实修订一键沉淀 Case |
| 主交互流 | `/backends`, `/spaces`, `/dispatch <任务>`, `/worktrees`, `/diff <id>`, `/followup <id> <要求>`, `/merge <id>`, `/learn [id]`, `/capture-eval <id>` | 对话内闭环全套派发、交付、学习与评测采集 |

---

## 7. 分批交付节奏与验收标准（DoD）

每批独立验收、零空壳、全量 `pytest` + `ruff` + `pyright` strict 0 错，用户显式确认后再 `git commit`：

1. **M5a：能力注册与适配器分层 + 细粒度权限编译 + 外部提权审批 + `spaces.toml` + `Dispatcher` + Worktree 交付闭环**
   - **实测验收**：
     - 内核不含任何 `mimocode` 硬编码，通过 `ExternalBackendAdapter` 分别验收 `GenericCliAdapter`（Fail-Closed）与 `MiMoCodeAdapter`；
     - `praxis backend register mimocode` 生成真实注册档案（含 `cli_version`）；`verify` 在版本未变且未超周期时零重测跳过，模拟版本变更时输出变更 Diff 且不自动改 `spaces.toml`，探针异常时完整保留旧档；
     - 隔离仓库实测 WSL `mimocode`：`mimocode.json` 精准生效（`lark-*`/`weread*` 为 `deny`、`praxis-*` 与放行研发技能为 `allow`），且退出前防篡改哈希通过、`git status` 洁净；
     - 外部 Worker 提权闭环实测：越界技能请求或运行中拒权（协议文件 & 流事件双保险）→ 存断点 + 入队 `jit_escalate`（含 `web_browser` 污点传播标红）→ `/approve` → `/resume` 重编权限续跑 → 退出吊销租约；
     - Worktree 交付闭环实测：`/diff` → `/followup` 原地续改 → `/merge` 冲突预检后干净合入源仓库并自动回收分支。
2. **M5b：分域 Skill 自进化 + Curator 生命周期 + 原子多文件 `skill_apply_patch`**
   - **实测验收**：
     - 端到端跑通 `/learn` → 原子多文件 `skill_apply_patch`（`SKILL.md` + Role 绑定同票预览）→ `/revise` → `/approve` 落盘 + `ledger.jsonl` → `Dispatcher` 按 `scope: space:<name>` 自动装配；
     - 护栏全覆盖：`builtin`/`user` 受保护、`locked`/`pinned` 生效、脚本自生成硬拦截、`archive`/`restore`/`rollback` 精确还原。
3. **M5c：Personal Eval + 零摩擦采集飞轮 + 消融评测**
   - **实测验收**：
     - `praxis eval capture <approval_id>` 成功从真实 `/revise` 历史生成 Golden Case；
     - `praxis eval --tier 1` 0 LLM 成本全绿；`--tier 2` 与 `--ablate` 跑通位置互换双跑盲测并输出胜率/ROI 报告。
