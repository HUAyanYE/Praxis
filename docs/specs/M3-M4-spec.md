# Praxis M3 & M4 详细工程规格书（Engineering Specification）

- **状态**：Approved（按 M3 → M4 分阶段交付，M3 严禁残留过渡脚手架）
- **前置依赖**：M1 & M2 已交付并全量验收（commit `070fa4b`）。
- **覆盖范围**：
  - **M3（受控写入闭环）**：主进程确定性审批门（Policy Gatekeeper + 哈希锁票据队列）、污点追踪作用域、`PersonalWiki` 乐观锁安全补丁引擎（`wiki_patcher.py`）、`L2 → L3` 两阶段离线睡眠蒸馏与信念冲突检测（`distiller.py`）、主交互流内批复命令。
  - **M4（双态执行底座）**：统一 `Ephemeral Worker` 契约与调度器（`detached` / `interactive_attached`）、四级物理沙箱（`tool_readonly` / `worktree_native` / `container_isolated` / `host_gated`）、Windows 零 PTY 坑前台直连与 Exit Hook 归流、`ActiveTimer` 极简双线熔断、`telemetry/runs.jsonl` 与周度 Top-N 异常瓶颈诊断。
- **明确非目标（留待 M5）**：`praxis eval` 个人消融评测引擎、7×24 `asyncio` 常驻守护进程与跨设备同步。

---

## 1. 扩展配置规格（`~/.praxis/config.toml` 增量段）

在 M1-M2 既有配置上纯增量扩展，零破坏性变更：

```toml
[gatekeeper]
default_approval_ttl_hours = 12              # 审批票据默认有效期，过期自动作废
auto_allow_clean_inbox_write = false         # 即使非污点态，写 20-Inbox/ 默认也走审批（可按需放开）

[distiller]
lookback_days = 7                            # 默认周度蒸馏回溯窗口
max_wiki_files_per_run = 8                   # Stage B 单次精读的 Wiki 文件上限，防爆上下文

[workers]
worktrees_root = "~/.praxis/worktrees"       # 独立 git worktree 统一存放根，不污染源仓库父目录
hard_ceiling_usd = 5.0                       # 无人值守防灾金额底线（人工在线可显式上调）
hard_ceiling_sec = 3600                      # 无人值守防灾有效耗时底线
zero_progress_checks = 3                     # 连续 N 次采样无文件变动且输出重复判定死循环
zero_progress_interval_sec = 45              # 死循环检测采样间隔

[workers.soft_pause_sec]
S = 300                                      # 5 min
M = 900                                      # 15 min
L = 1800                                     # 30 min

[workers.env_passthrough]
# worktree_native 启动子进程时的环境变量白名单（其余敏感凭证全部剥离）
allow = ["PATH", "SYSTEMROOT", "COMSPEC", "TEMP", "TMP", "USERPROFILE", "HOME", "LANG", "PYTHONUTF8"]

[workers.backends.claude]
# 外部成熟 Coding CLI 适配器声明（可按实际使用增删 codex / gemini / custom）
executable = "claude"
detached_args = ["-p", "{prompt}", "--output-format", "json"]
interactive_args = ["{prompt}"]
env_keys = ["ANTHROPIC_API_KEY"]             # 仅透传该后端运行必需的单一模型 Key

[workers.container]
default_image = "python:3.12-slim"           # container_isolated 默认无特权镜像
```

**硬件/宿主机脚本白名单（`~/.praxis/host-scripts.toml`，`host_gated` 专用）**：
```toml
[scripts.esp32_serial_peek]
command = ["py", "-m", "serial.tools.miniterm", "{port}", "115200"]
arg_patterns = { port = "^COM\\d{1,2}$" }
require_approval = false                     # 纯只读探针，可配置免批

[scripts.esp32_flash]
command = ["esptool", "--port", "{port}", "write_flash", "0x0", "{firmware}"]
arg_patterns = { port = "^COM\\d{1,2}$", firmware = "^[\\w./\\\\-]+\\.bin$" }
require_approval = true                      # 物理写操作，强制过审批门
```

---

## 2. M3 核心数据契约（`src/praxis/schemas/approval.py`）

全部模型继承 `pydantic.BaseModel`，统一 `ConfigDict(extra="forbid", frozen=True)`。

### 2.1 结构化 Wiki 编辑原语（杜绝 LLM 手写行号 Diff 失败）
LLM 绝不直接生成带行号的 unified diff，只允许输出 4 种确定性文件编辑原语，由 Python `difflib` 确定性生成绝对合法的预览 Diff，并绑定原文件 `base_sha256` 乐观锁：

```python
class WikiCreateFileOp(BaseModel):
    op: Literal["create_file"] = "create_file"
    rel_path: str                            # 限 10-Topics/<topic>/*.md 或 20-Inbox/*.md
    content: str = Field(min_length=1, max_length=64_000)

class WikiReplaceBlockOp(BaseModel):
    op: Literal["replace_block"] = "replace_block"
    rel_path: str
    target_exact: str = Field(min_length=1)  # 必须在原文件中精确出现 1 次
    replacement: str                         # 允许空串（删除段落）

class WikiAppendSectionOp(BaseModel):
    op: Literal["append_section"] = "append_section"
    rel_path: str                            # 如 AGENTS.md / _index.md 追加行
    content: str = Field(min_length=1, max_length=16_000)

class WikiDeleteFileOp(BaseModel):
    op: Literal["delete_file"] = "delete_file"
    rel_path: str                            # 严禁删除 AGENTS.md 与 00-Me/*
    reason: str = Field(min_length=1, max_length=240)

WikiEditOp = Annotated[
    WikiCreateFileOp | WikiReplaceBlockOp | WikiAppendSectionOp | WikiDeleteFileOp,
    Field(discriminator="op"),
]

class CompiledWikiPatch(BaseModel):
    """经确定性编译与校验后的不可变补丁包（带乐观锁指纹）。"""
    rel_path: str
    op: Literal["create", "modify", "delete"]
    base_sha256: str | None                  # 新建文件为 None；修改/删除必含编译时原文件 SHA-256
    new_content: str | None                  # 删除文件为 None
    unified_diff: str                        # 由 difflib.unified_diff 确定性生成
```

### 2.2 审批票据与载荷判别联合体
```python
ActionType = Literal[
    "wiki_apply_patch",
    "jit_escalate",
    "host_cmd",
    "budget_extend",
    "external_io",
]
PolicyDecision = Literal["allow", "deny", "require_approval"]
ApprovalStatus = Literal["pending", "approved", "rejected", "expired", "executed", "failed"]

class WikiPatchActionPayload(BaseModel):
    action_type: Literal["wiki_apply_patch"] = "wiki_apply_patch"
    patches: list[CompiledWikiPatch] = Field(min_length=1)
    commit_message: str = Field(min_length=1, max_length=160)
    source_logs: list[str] = Field(default_factory=list)

class JitEscalateActionPayload(BaseModel):
    action_type: Literal["jit_escalate"] = "jit_escalate"
    task_id: str
    requested_capability: Literal["network_readonly", "worktree_write", "host_script"]
    justification: str = Field(min_length=1, max_length=300)
    duration_sec: int = Field(default=300, ge=30, le=3600)

class HostCmdActionPayload(BaseModel):
    action_type: Literal["host_cmd"] = "host_cmd"
    script_name: str
    resolved_argv: list[str] = Field(min_length=1)
    cwd: str

class BudgetExtendActionPayload(BaseModel):
    action_type: Literal["budget_extend"] = "budget_extend"
    task_id: str
    add_soft_sec: int = Field(ge=60, le=7200)
    new_hard_ceiling_usd: float | None = Field(default=None, gt=0)

class ExternalIOActionPayload(BaseModel):
    action_type: Literal["external_io"] = "external_io"
    target: str
    operation: str
    summary: str

ApprovalPayload = Annotated[
    WikiPatchActionPayload
    | JitEscalateActionPayload
    | HostCmdActionPayload
    | BudgetExtendActionPayload
    | ExternalIOActionPayload,
    Field(discriminator="action_type"),
]

class ApprovalTicket(BaseModel):
    approval_id: str                         # 26 位 ULID
    task_id: str | None = None
    created_at: datetime
    expires_at: datetime
    action_type: ActionType
    tainted: bool                            # ★ 污点红标：本次调用链是否接触过 external_untrusted
    payload_hash: str                        # "sha256:<hex>"，对 action_payload 规范 JSON 计算
    preview: str                             # 人类可读精炼预览（如 unified diff 或精确命令）
    reason: str = Field(min_length=1, max_length=300)
    status: ApprovalStatus = "pending"
    action_payload: ApprovalPayload
    decided_at: datetime | None = None
    decision_note: str | None = None
```

---

## 3. M3 主进程确定性审批门与污点追踪规格（`src/praxis/gatekeeper/`）

### 3.1 污点追踪作用域（`TaintContext`）
- **作用域绑定**：`TaintContext` 绑定于**单次任务/蒸馏/交互链**，绝不跨任务永久污染整台机器；
- **单调传染律**：一旦本调用链读入任何 `trust == "external_untrusted"` 的 `LogEvent`、外部网页或 `worker_return`，`taint.mark_tainted(source_id)` 立即将 `tainted` 不可逆置为 `True`；**没有任何工具或 LLM 指令能把 `tainted` 改回 `False`**。

### 3.2 确定性策略引擎（`gatekeeper/policy.py`）
纯函数，零 LLM 参与：

```python
def evaluate_policy(
    action_type: ActionType,
    target_resource: str,
    *,
    tainted: bool,
    auto_allow_clean_inbox_write: bool = False,
) -> PolicyDecision:
```

**确定性判定表（自上而下首条命中）**：
1. `target_resource` 命中路径穿越（`..`）、`.git/`、`.obsidian/` 或 `~/.praxis/` 密钥目录 → **`deny`**；
2. `action_type == "wiki_apply_patch"` 且目标为 `00-Me/*` 或 `AGENTS.md` 或 `10-Topics/*` → 恒 **`require_approval`**（`PersonalWiki` 默认只读铁律）；
3. `action_type == "wiki_apply_patch"` 且目标仅在 `20-Inbox/*` → 若 `not tainted and auto_allow_clean_inbox_write` 则 `allow`，否则 **`require_approval`**；
4. `tainted == True` 且任何写/提权/外发动作 → 恒 **`require_approval`**（票据强制置 `tainted=True` 亮红标）；
5. `action_type in ("jit_escalate", "host_cmd", "budget_extend", "external_io")` → **`require_approval`**（注：`host_cmd` 若命中白名单中显式声明 `require_approval = false` 且 `not tainted` 的只读探针可放行）。

### 3.3 哈希锁与防 TOCTOU（`gatekeeper/approvals.py`）
- **规范哈希计算**：`compute_payload_hash(payload) = "sha256:" + sha256(json.dumps(payload.model_dump(mode="json"), sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()`；
- **持久化存储**：`~/.praxis/approvals.json`（采用 `atomic_write_text` 原子替换）；
- **批准执行校验链（`approve(approval_id, now)`）**：
  1. 校验票据状态必须为 `pending`；
  2. 校验 `now <= ticket.expires_at`，超时则标 `expired` 并抛出 `ApprovalExpiredError`；
  3. **重新计算 `compute_payload_hash(ticket.action_payload)` 并与 `ticket.payload_hash` 做常量时间比对**，不等则立即抛出 `ApprovalTamperedError`（防磁盘被篡改或 TOCTOU）；
  4. 调用对应确定性执行器（如 `WikiPatcher.apply()`）；成功则标 `executed`、写一条 `system_audit(action="approval_executed")` 进 `PersonalLog`；失败则标 `failed` 并保留详细错误；
- **驳回回流（`reject(approval_id, reason, now)`）**：
  - 标 `rejected` 并写一条 `LogEvent(kind="human_note", trust="owner", payload=HumanNotePayload(text=f"[Approval Rejected {approval_id}] {reason}"))` 进 `PersonalLog`，供后续投影纠偏与 M5 `Personal Eval` 负样本挖掘。

### 3.4 `PersonalWiki` 乐观锁打补丁引擎（`gatekeeper/wiki_patcher.py`）
1. **编译阶段（`compile_ops(wiki_dir, ops) -> list[CompiledWikiPatch]`）**：
   - 校验所有 `rel_path` 严格落在 `wiki_dir` 内、仅限 `.md`、禁止触碰 `.git/` 和 `.obsidian/`、禁止删除 `AGENTS.md` 与 `00-Me/*`；
   - 对 `create_file` 校验 3 行 YAML Frontmatter（`type`、`updated`、`summary`）合法；
   - 对 `replace_block` 校验 `target_exact` 在原文件中**精确出现 1 次**（0 次或 ≥2 次均抛出 `AmbiguousPatchTargetError`，杜绝误改）；
   - 计算原文件 `base_sha256` 与 `difflib.unified_diff`；
2. **落盘阶段（`apply_patch_payload(wiki_dir, payload)`）**：
   - **第一步全量乐观锁核验**：对 `payload.patches` 中每一项重新计算当前磁盘文件 SHA-256——**只要有任何一个文件与 `base_sha256` 不一致（例如你在 Obsidian 里刚手动改过它），整批立即中止抛出 `WikiConcurrentEditError`，零文件被覆盖！**
   - **第二步原子写入**：全部核验通过后，依次 `atomic_write_text` 或 `unlink`；
   - **第三步自动 Git 提交**：执行 `git -C <wiki_dir> add -- <changed_files>` 与 `git -C <wiki_dir> commit -m <commit_message>`（只暂存本次补丁涉及的精确路径，绝不 `git add .` 误提交你在 Obsidian 里的其他未保存草稿！）。

---

## 4. M3 `L2 → L3` 两阶段离线睡眠蒸馏与信念冲突检测（`src/praxis/memory/distiller.py`）

为解决「给 LLM 喂整座 `PersonalWiki` 会爆上下文与稀释注意力」，采用**两阶段路由蒸馏**：

```python
class BeliefConflict(BaseModel):
    wiki_rel_path: str
    old_claim_excerpt: str
    new_evidence_log_id: str                 # 必须存在于本批 Log 中，确定性校验防幻觉
    conflict_explanation: str
    suggested_direction: str

class DistillStageAOutput(BaseModel):
    wiki_paths_to_read: list[str] = Field(max_length=8)
    focus_summary: str

class DistillStageBOutput(BaseModel):
    wiki_edits: list[WikiEditOp] = Field(default_factory=list)
    belief_conflicts: list[BeliefConflict] = Field(default_factory=list)
    commit_message: str = Field(default="chore(distill): update knowledge from recent logs")
    nothing_to_distill_reason: str | None = None
```

**执行流水线（`async def run_distill(days=7)`）**：
1. 收集输入：未消费的 `distill-queue.json` 候选 + 最近 `days` 天的 `LogEvent`（剔除 `system_audit`），同步维护 `TaintContext`（若任一输入 `trust == "external_untrusted"` 则 `tainted = True`）；
2. **Stage A（粗筛定位）**：把输入事件 + `PersonalWiki` 常驻层（`AGENTS.md` 地图 + `00-Me/profile.md` + `00-Me/principles.md`）喂给 LLM，输出最多 `max_wiki_files_per_run`（默认 8）个需要深读的 Wiki 路径；
3. **Stage B（精读提纯 + 冲突检测）**：通过 `WikiReader` 读出这 ≤ 8 篇文件原文，喂给 LLM 生成 `DistillStageBOutput`（Prompt 强约束遵循 `00-Me/principles.md` 深度红线：禁止要点清单复述，必须下钻矛盾、机理、权衡与边界）；
4. **确定性编译与拆分制票**：
   - 校验每条 `BeliefConflict.new_evidence_log_id` 真实存在于本批输入中；
   - 按**目标目录分组制票**（`00-Me/` 修改单独一张票、`10-Topics/<topic>/` 按主题各自一张票、`20-Inbox/` 单独一张票），确保用户可以**细粒度逐票批准或驳回**，不搞全盘捆绑；
   - 通过 `WikiPatcher.compile_ops` 确定性编译生成 `unified_diff` 与 `base_sha256`（若某条 `replace_block` 定位失败，自动把精准报错反馈给 LLM 原地修正重试 1 次）；
   - 将票据写入 `~/.praxis/approvals.json`，**绝不直接改动 `PersonalWiki`**；
   - 仅当票据成功执行（`approved → executed`）后，才把对应 `distill-queue.json` 候选项标为 `consumed = True`。

---

## 5. M4 核心数据契约与独立运行度量（`schemas/worker.py` & `schemas/telemetry.py`）

```python
WorkerMode = Literal["detached", "interactive_attached"]
SandboxProfile = Literal[
    "tool_readonly",
    "worktree_native",
    "container_isolated",
    "host_gated",
]
SizeTier = Literal["S", "M", "L"]
WorkerOutcomeStatus = Literal[
    "succeeded",
    "failed",
    "aborted_loop",
    "paused",
    "detached_completed",
]

class WorkerBudget(BaseModel):
    est_tier: SizeTier = "M"
    soft_pause_sec: int = Field(ge=30)
    hard_ceiling_usd: float = Field(gt=0)
    hard_ceiling_sec: int = Field(ge=60)

class WorkerInvocation(BaseModel):
    task_id: str                             # 26 位 ULID
    mode: WorkerMode
    role_profile: str | None = None          # 如 "roles/code-auditor.md"
    backend: str                             # "inhouse_subagent" 或 config 中声明的外部 CLI 名
    sandbox_profile: SandboxProfile
    target_repo: Path | None = None
    spec: str = Field(min_length=1, max_length=16_000)
    context_files: list[str] = Field(default_factory=list)
    budget: WorkerBudget

class WorkerReturn(BaseModel):
    task_id: str
    status: WorkerOutcomeStatus
    artifacts: list[str] = Field(default_factory=list)
    summary: str
    transcript_ref: str | None = None
    trust: TrustLevel = "external_untrusted"
    active_sec: float = Field(ge=0.0)
    cost_usd: float = Field(default=0.0, ge=0.0)

class RunMetric(BaseModel):
    """独立落盘于 ~/.praxis/telemetry/runs.jsonl，不污染 PersonalLog。"""
    task_id: str
    ts: datetime
    backend: str
    model: str
    est_tier: SizeTier
    active_sec: float = Field(ge=0.0)        # 严格剔除挂起等待审批时长
    cost_usd: float = Field(ge=0.0)
    outcome: Literal["succeeded", "paused_resumed", "aborted_loop", "failed"]
```

---

## 6. M4 四级物理沙箱与双态 Worker 调度规格（`src/praxis/workers/`）

### 6.1 四级沙箱确定性实现（`workers/sandbox.py`）
| 档位 | 物理落地细节 | 安全硬约束 |
| :--- | :--- | :--- |
| **`tool_readonly`** | 仅向内置子 Agent 注册受白名单保护的只读工具（`read_wiki`、`search_log`、目标目录只读 `read_file`），物理不注册 `shell`/`write`/`http` | 0ms 启动，Windows/Linux 全兼容 |
| **`worktree_native`** | 1. 跑 `git -C <repo> worktree add ~/.praxis/worktrees/<task_id> -b praxis/<task_id>`；<br>2. 将装配好的 `.praxis_context.md` 写入 worktree 并追加至 `<worktree_gitdir>/info/exclude`（防污染 `git status`）；<br>3. 环境变量清洗：只保留 `env_passthrough.allow` + 该后端 `env_keys` | 物理保护主分支 100% 可逆，剥离无关敏感凭证，复用外部 CLI 原生沙箱 |
| **`container_isolated`** | 检测 `docker info`（**不可用时直接抛 `SandboxUnavailableError`，严禁静默降级到宿主机裸跑！**）；构造命令 `docker run --rm --network=none --cap-drop=ALL --security-opt=no-new-privileges --read-only --tmpfs /tmp -v <wt_path>:/workspace -w /workspace <image> ...` | 专跑陌生/不可信第三方代码，物理隔绝宿主机 `PersonalWiki` 与工作机文件 |
| **`host_gated`** | 读取 `~/.praxis/host-scripts.toml`，校验脚本名在白名单内、全部实参匹配 `arg_patterns` 正则且**以 argv 列表执行（严禁 `shell=True` 防命令注入！）**；`require_approval=true` 或 `tainted=True` 时一律经 `PolicyGatekeeper` 制票审批 | 诚实直通串口/烧录器等硬件外设，绝不造假沙箱 |

### 6.2 `ActiveTimer` 与极简双线熔断（`workers/runner.py`）
- **`ActiveTimer`**：`start()` / `pause()` / `resume()` / `elapsed()` —— 凡进入 `SUSPENDED_WAITING_APPROVAL` 或 `soft_pause` 挂起态立即 `pause()`，批复恢复时 `resume()`，确保 `active_sec` 剔除所有人为等待时长；
- **零进展死循环检测（`detached` 后台态）**：每隔 `zero_progress_interval_sec`（默认 45s）采样一次 `(worktree_git_status_hash, last_20_output_lines_hash)`；若连续 `zero_progress_checks`（默认 3 次）两项哈希完全不变，立即挂起并提示疑似死循环；
- **双线阈值**：
  - `elapsed >= soft_pause_sec`：
    - 对本进程 `inhouse_subagent`：直接挂起 `asyncio.Event` 原地暂停并生成 `BudgetExtendActionPayload` 票据，批复后原地恢复；
    - 对外部 CLI `detached` 子进程（规避 Windows 无 `SIGSTOP` / `NtSuspendProcess` 断连坑）：优雅终止子进程并**完整保留当前 `worktree` 现场与进度**，生成 `BudgetExtendActionPayload` 票据；批复后由 Runner 携带已有 `git diff` 进度续跑下一轮；
  - 无人值守 `detached` 态达到 `hard_ceiling_usd` 或 `hard_ceiling_sec` → 安全中止、保留现有 `worktree` 产物与日志、记 `outcome="aborted_loop"`。

### 6.3 双态执行与 Windows 零 PTY 坑归流（`workers/external_cli.py` & `workers/inhouse.py`）
1. **内置只读子 Agent（`workers/inhouse.py`）**：
   - 使用 `LLMClient.chat_turn` + `tool_readonly` 工具集独立运行，挂载 `roles/<name>.md` 作为独立顶部 System Prompt（例如 `roles/red-team.md` 剥离主线程讨论惯性做冷酷对抗评审）；
   - 完结后返回干净 `WorkerReturn`，子内存当场销毁。
2. **外部 CLI 后台托管（`mode = "detached"`）**：
   - `asyncio.create_subprocess_exec` 无头运行，实时流式写入 `PersonalLog/transcripts/worker_<task_id>.log` 并挂接 `ActiveTimer` 与双线监控；
   - 结束后经 Exit Hook 结算 `WorkerOutcomePayload(trust="external_untrusted", repo=target_repo.name)` 写入 `PersonalLog` + `IndexDB` + 写一行 `RunMetric` 进 `telemetry/runs.jsonl`。
3. **外部 CLI 前台直连（`mode = "interactive_attached"`）**：
   - **Windows 原生零 PTY 坑方案**：`subprocess.run(argv, cwd=wt_path, env=sanitized_env)` 直接继承宿主机当前终端 `stdin/stdout/stderr`，100% 保留目标 CLI 的原生彩字、方向键与快捷键体验；
   - **Exit Hook 三路确定性归流**：
     1. 确定性采集 `worktree` 的 `git status --short` + `git diff --stat` + 截断后的 `git diff`（铁证，无需脆弱终端录屏）；
     2. 终端提示一行可选输入：`[Praxis Exit Hook] 一句话补充本次关键结论（直接回车跳过，自动基于 git diff 归流）:`；
     3. 调 `LLMClient.complete_json` 综合 `Spec + git diff + 用户补充` 生成语义摘录：用户亲口补充单独保留为 `human_note(trust="owner")`（若有），代码改动与 Worker 摘要落为 `worker_outcome(trust="derived" 或 "external_untrusted", repo=...)`，并写入 `telemetry/runs.jsonl`、自动触发 `Projector` 更新 `L1`！

### 6.4 周度离线 Top-N 异常瓶颈诊断（`workers/bottlenecks.py`）
纯确定性 25 行脚本，挂载在 `praxis distill` 末尾顺手输出（零 LLM 成本）：
- 读取最近 `days` 天的 `~/.praxis/telemetry/runs.jsonl`；
- 筛选并展示三类异常：① `active_sec` / `cost_usd` Top 3；② `est_tier == "S"` 但 `active_sec > soft_pause_sec["S"]` 的预期偏差样本；③ 所有 `outcome == "aborted_loop"` 样本；
- 按 `task_id` 关联查询 `PersonalLog` 里的对应 `worker_outcome.summary`，直接指出高频卡点。

---

## 7. M3 & M4 新增 CLI 与主交互流指令

| 命令 / 流内指令 | 所属里程碑 | 行为 |
| :--- | :--- | :--- |
| `praxis distill [--days 7]` | M3 | 跑两阶段离线蒸馏 + 信念冲突检测 + 周度 Top-N 瓶颈诊断，生成待审票据进 `approvals.json`（绝不直接改 Wiki） |
| `praxis approvals [list]` | M3 | 用 `rich` 表格列出所有 `pending` 票据（标明 `tainted` 红标、剩余有效期与摘要） |
| `praxis approve <id>` | M3 | 校验未过期 + `payload_hash` 一致 + Wiki 乐观锁 `base_sha256` 一致 → 执行落盘与 Git commit + 记审计 |
| `praxis reject <id> --reason "..."` | M3 | 标 `rejected` 并将驳回理由以 `trust="owner"` 写入 `PersonalLog` 供纠偏与 M5 负样本沉淀 |
| `praxis run --backend <name> --repo <dir> --spec "..." [--role ...] [--tier M] [--sandbox worktree_native]` | M4 | 派发后台托管 `detached` Worker，完结自动 Exit Hook 归流 |
| `praxis attach --backend <name> --repo <dir> [--role ...] [--spec "..."]` | M4 | 装配最小上下文包、建独立 `worktree` 并前台直连外部 CLI，退出自动 Squash Merge 归流 |
| `praxis red-team <file_or_prompt>` | M4 | 快捷拉起 `inhouse_subagent` + `tool_readonly` + `roles/red-team.md` 独立对抗评审 |
| `praxis worktree clean` | M4 | 安全清理已合并或用户确认废弃的 `~/.praxis/worktrees/*` |
| 主交互流内 `/approvals` `/approve <id>` `/reject <id> <reason>` | M3 | 在 `praxis` 主连续流中直接查看与批复待审票据，无需切终端 |

---

## 8. M3 & M4 自动化测试矩阵（共 22 项，全部离线可跑）

| 测试文件 | 必测用例清单（共 22 项） |
| :--- | :--- |
| `tests/test_gatekeeper.py` | 1. 策略引擎判定矩阵：`.git/` 恒 `deny`、`PersonalWiki` 恒 `require_approval`、`tainted=True` 强制升级审批；<br>2. `TaintContext` 单调传染且不可反向清除；<br>3. 篡改 `approvals.json` 载荷后 `approve()` 因 `payload_hash` 不匹配必抛 `ApprovalTamperedError`；<br>4. 过期票据必抛 `ApprovalExpiredError` 并自动标 `expired`；<br>5. `reject()` 写入 `trust="owner"` 驳回记录至 `PersonalLog`。 |
| `tests/test_wiki_patcher.py` | 6. `create_file` 缺少 3 行 Frontmatter 或试图路径穿越必拒绝；`delete_file` 禁止删 `00-Me/*` 和 `AGENTS.md`；<br>7. `replace_block` 精准命中 1 次生成合法 `difflib` unified diff；0 次或 ≥2 次命中抛 `AmbiguousPatchTargetError`；<br>8. **乐观锁测试**：制票后模拟在 Obsidian 手改目标文件，审批执行必抛 `WikiConcurrentEditError` 且零覆盖；<br>9. 正常审批落盘后仅暂存补丁涉及路径并自动生成干净 Git commit（不误提交 Wiki 内其他未追踪草稿）。 |
| `tests/test_distiller.py` | 10. 两阶段蒸馏（Stage A 选 ≤8 文件 → Stage B 精读提炼）只产出 `ApprovalTicket`，绝不直接改写 `PersonalWiki`；<br>11. 信念冲突检测校验 `new_evidence_log_id` 必在输入批次内；<br>12. 按目录拆分票据（`00-Me/` 与 `10-Topics/` 分开制票），批准其一不影响另一张；<br>13. 输入含 `external_untrusted` 时生成的票据强制带 `tainted=True`；<br>14. 审批执行成功后对应 `distill-queue.json` 候选项置 `consumed=True`。 |
| `tests/test_sandbox.py` | 15. `tool_readonly` 无写/Shell 工具注册，路径越界必拦截；<br>16. `worktree_native` 创建独立分支、写入 `.praxis_context.md` 且 `git status --porcelain` 保持干净（已进 `info/exclude`），环境变量成功剥离非白名单敏感 Key；<br>17. `container_isolated` 检测到 Docker 不可用时必抛 `SandboxUnavailableError`，绝不静默降级宿主机裸跑；<br>18. `host_gated` 拦截未注册脚本名、拦截非法参数正则、`require_approval=true` 脚本强制过审批门且禁止 `shell=True`。 |
| `tests/test_worker_runner.py` | 19. `ActiveTimer` 挂起期间严格不计入 `active_sec`；<br>20. 模拟 `detached` Worker 连续 3 次无文件变动+重复输出触发零进展死循环挂起；模拟触及 `soft_pause` 挂起并经 `BudgetExtendActionPayload` 批准后恢复；<br>21. `interactive_attached` 退出后 Exit Hook 自动采集 `git diff` + 可选用户补充，正确拆分 `owner` 与 `worker_outcome` 归流进 `PersonalLog`、写入 `telemetry/runs.jsonl` 并触发 `Projector`；<br>22. `analyze_bottlenecks` 正确按 `active_sec` / `cost_usd` 识别 Top 3 与 `S` 级超预期偏差样本。 |
