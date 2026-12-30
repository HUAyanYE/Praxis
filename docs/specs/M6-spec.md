# Praxis M6 详细工程规格书（Engineering Specification）

- **状态**：Approved v2（已吸收 4 种异构采集形态、无损 WAL 统一口径与 `query_signals` 统一读取过滤面，按 M6a → M6b → M6c 分批实施并逐阶段独立子代理评审）
- **前置依赖**：
  - M1–M5b 核心底座已落地并全量验收（commit `134afaf`，94/94 tests、`ruff` / `pyright` strict 全绿）；
  - 顶层架构总纲已对齐重构（commit `ebddfa9`，[01-architecture.md](../01-architecture.md)、[README.md](../../README.md)、[AGENTS.md](../../AGENTS.md)）；
  - M5c（Personal Eval 框架）按计划暂缓，待新主航道跑通真实日常使用后再重启。
- **核心目标**：在不引入任何重型运行时或常驻守护的前提下，补齐 Praxis 微内核缺失的两大主航道并解耦交互层：
  1. **M6a（`Source` 统一信号面 + 外置媒体存储 + 统一查询过滤面）**：
     - 统一只读 `Signal` 协议 + `AttachmentRef` / `BlobStore` 外置媒体区；
     - 前端开放支持 **4 种异构采集形态**（内置确定性探针 `local_git`、外部 Push 含非结构化素材按需归一、外部 CLI/工具 `command`、以及复用现有 `WorkerRunner` 的智能采集 `worker`）；
     - 统一经内核 `SourcePipeline` 完成信任覆写、幂等去重、脱敏与 0-LLM 规则分流（`drop / log_only / evaluate`）；
     - 原地扩展 `PersonalLog` 的 `ExternalEventPayload` 无损保留统一口径字段，并在派生 `IndexDB` 上暴露**唯一统一查询过滤接口 `query_signals(...)`**，供用户、`ChatEngine`、`DecisionRecommender` 与 `Worker` 共用（零平行数据库、零冗余临时队列文件）。
  2. **M6b（`Decision Recommender` 主动决策推荐面 + 动态决策边界）**：
     - 通过 `query_signals(route_action="evaluate", after_event_id=...)` 按游标消费新信号，融合 Worker 执行进度、L1 活跃黑板与个人原则；
     - 经「必要 × 有用」双漏斗产出最多 1–3 张可执行 `DecisionCard`，拍板直连执行器，忽略/驳回自动沉淀进 `decision-boundary.json` 动态校准触发阈值。
  3. **M6c（`Channel` 抽象解耦 + 多模态附件 + 多 Worker 焦点切换）**：
     - 落地「5 进 5 出」Channel 契约与 `ChannelRouter`，按 `channel_id` 独立维护 `active_target`（`main` ⇄ `worker:<task_id>`，后台事件绝不抢焦点）；
     - 区分 `local_trusted` 与 `remote_relayed` 安全与出站脱敏边界，并将近 2,000 行的 `chat.py` 抽薄重构为 `CliChannel` + 异构远程 Channel 契约验证。
- **明确非目标（严守极薄微内核红线）**：
  - 不在内核内写死任何具体第三方平台 SDK（不内置 IMAP、GitHub SDK、飞书/Telegram SDK、Apple Health、Whisper/FFmpeg）；
  - 不引入 7×24 常驻后台守护进程（由启动时、手动 `praxis sync`、或操作系统自带计划任务按需触发）；
  - 不破坏既有 M1–M5b 的 94 项测试与主命令兼容性。

---

## 1. M6 端到端数据流总览

```mermaid
flowchart TD
    subgraph Channels["1. Channel（双向交互控制端，各端独立 active_target）"]
        PC["CliChannel (local_trusted)"]
        Mob["Remote Channel Bridge (remote_relayed)"]
    end

    subgraph Sources["2. Source 前端（4 种异构采集形态，不绑死脚本）"]
        Probe["① 内置确定性探针 (local_git)"]
        Push["② 外部 Push (ingest / inbox，结构化或原始素材)"]
        CmdSrc["③ 外部 CLI/工具 (command)"]
        WorkSrc["④ 隔离只读 Worker 智能采集 (worker)"]
    end

    Sources -->|"结构化 0-LLM 直通 / 非结构化可选 Normalizer 归一"| Pipe["内核 SourcePipeline\n信任覆写 + 幂等去重 + 脱敏 + 0-LLM 规则分流"]
    Pipe -->|"log_only / evaluate"| WAL["PersonalLog WAL (无损 ExternalEventPayload)"]
    WAL --> Idx["派生 IndexDB: query_signals(...) 统一查询过滤面"]

    Idx -->|"用户直查 / ChatEngine 只读工具"| Router["ChannelRouter\n(鉴权 / 焦点路由 / 出站脱敏)"]
    Idx -->|"按游标读 evaluate 信号"| Dec["DecisionRecommender\n(必要 × 有用 双漏斗)"]
    L1["L1 StateStore + Worktrees/Checkpoints"] --> Dec
    Bound["decision-boundary.json + 00-Me"] --> Dec

    Dec -->|"1~3 张可执行 DecisionCard"| Router
    Router <-->|"5 进 5 出契约"| Channels
    Router -->|"active_target = main"| Main["ChatEngine (单一无状态 Epoch)"]
    Router -->|"active_target = worker:<id>"| Relay["WorkerRunner (原地 followup/resume)"]
    Router -->|"decision_response / approval"| Gate["ApprovalQueue & Dispatcher"]
    Gate -->|"采纳/忽略/静音反馈"| Bound
    Gate --> Relay
    Relay -->|"进度 / 提问 / Exit Hook"| WAL
    Relay -->|"worker_event (带 task_id，不抢焦点)"| Router
```

---

## 2. Pillar A（M6a）：`Source` 统一信号面、外置媒体与统一查询过滤层

### 2.1 受控外置媒体存储（`src/praxis/storage/blobs.py`）

为支撑图片、音视频、文件与网络链接，同时保证 `PersonalLog` 永远是轻量的纯文本 JSONL + Git：

```python
AttachmentKind = Literal["image", "audio", "video", "file", "url"]

class AttachmentRef(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    attachment_id: str                       # 26-char ULID
    kind: AttachmentKind
    mime_type: str = Field(default="application/octet-stream", max_length=120)
    size_bytes: int = Field(default=0, ge=0)
    sha256: str | None = None                # "sha256:..."（url 类型为 None）
    local_path: str | None = None            # 相对 ~/.praxis/blobs/ 的安全路径
    url: str | None = None                   # 仅 kind == "url" 时必填
    filename: str = Field(default="", max_length=200)
    caption: str = Field(default="", max_length=400)
```

- **物理布局**：`~/.praxis/blobs/<sha256[:2]>/<sha256><safe_ext>`（内容寻址自动去重，默认单文件上限 50 MiB）。
- **路径与安全硬护栏**：
  - 全部经 `safe_resolve_under()` 校验，禁止路径穿越；
  - `BlobStore.stage_for_worker(ref, worktree_path)`：将指定附件以只读副本投放到 `<worktree>/.praxis_attachments/<filename>` 并通过既有 `file_lock` 写入 `<git-common-dir>/info/exclude`，确保 Worker 能读取截图/文档而不暴露宿主机路径、也不污染 `git status`。
- **URL 信任红线**：任何 `kind == "url"` 的附件本身仅为引用；一旦抓取其远端内容，抓取产物**强制标记 `trust = "external_untrusted"`** 并置位 `TaintContext`。

### 2.2 标准化信号协议（`src/praxis/schemas/signal.py`）

```python
SignalCategory = Literal[
    "repo_activity",
    "file_change",
    "message",
    "mail",
    "calendar",
    "health",
    "task_progress",
    "custom",
]
SignalRouteAction = Literal["drop", "log_only", "evaluate"]

class Signal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str = Field(min_length=1, max_length=64)    # [a-z0-9][a-z0-9_-]*
    external_id: str = Field(min_length=1, max_length=200) # 来源侧幂等去重键
    ts: datetime                                           # 必须 tz-aware
    trust: Literal["derived", "external_untrusted"]        # 禁止 Source 冒充 owner!
    category: SignalCategory = "custom"
    title: str = Field(min_length=1, max_length=200)
    summary: str = Field(min_length=1, max_length=8_000)
    url_or_ref: str | None = None
    tags: list[str] = Field(default_factory=list)
    attachments: list[AttachmentRef] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)
    raw_metadata: dict[str, str] = Field(default_factory=dict)
```

- **不可伪造的信任归属**：`Signal.trust` 类型层面就不允许 `"owner"`（`owner` 专属于鉴权通过的 `Channel`）；且入站时**强制由 `~/.praxis/sources.toml` 的静态源配置覆盖**（未配置源默认 `external_untrusted`），严禁任何外部采集端自行提权。

### 2.3 四种异构采集形态与适配器分层（`src/praxis/sources/`）

采集绝不绑定“写脚本”；内核定义轻量 `SourceAdapter` 协议，前端支持 4 种采集形态并全部汇入同一条 `SourcePipeline`：

1. **内置确定性探针（`adapter = "local_git"`，`sources/local_git.py`）**
   - 直接监控配置的本地 Git 仓库 `HEAD` commit + 脏工作区 + 分支状态变化（`trust = "derived"`，0 LLM，无变化返回空列表）。
2. **外部被动 Push 投递（`adapter = "push_only"`，`sources/inbox.py`）**
   - 适配手机快捷指令、手表导出、邮件转发规则、Webhook 桥接或人工随手投递：
     - CLI：`praxis ingest --source <id> [--file <path> | --title ... --summary ... --metric k=v --attach <path>]`；
     - 原子 Inbox 目录：`~/.praxis/inbox/*.json`（及 `.txt` / `.md` 原始素材），`praxis sync` 按序消费，成功移至 `.processed/`、失败移至 `.failed/` 并保留错误详情。
   - **结构化直通 vs 原始素材按需归一（`SignalNormalizer`）**：
     - 投递内容已是标准 `Signal` JSON → **0 LLM 直通**；
     - 投递内容为非结构化原始文本/长邮件且该源开启 `normalize_unstructured = true` → 经单次极薄 `SignalNormalizer`（`complete_json`）提取为标准 `Signal`（含 `title / category / summary / tags / metrics`）再进入 `SourcePipeline`。
3. **外部 CLI / 工具拉取（`adapter = "command"`，`sources/command.py`）**
   - 调用用户在 `sources.toml` 中显式注册的只读命令数组（`shell=False`，严禁命令拼接，带 `timeout_sec` 与 `max_stdout_bytes = 512KB`），通过 `PRAXIS_SOURCE_CURSOR` 传入游标，解析 stdout 中的 JSON / JSONL 输出为 `Signal`。
4. **隔离只读 Worker 智能采集（`adapter = "worker"`，`sources/worker_source.py`）**
   - 针对没有干净 API、需要公网翻页/读复杂非结构化来源或经受控外部 Worker 采集的场景（如盯项目发布页、追踪外部动态）；
   - **直接复用既有 `WorkerRunner`**（默认运行在 `web_readonly` 或受控只读沙箱，零新爬虫引擎），按固定 `Signal` JSON Schema 提取结构化结果，**强制标记 `trust = "external_untrusted"`**。

单源拉取失败时捕获异常并记录 `last_error`，**完整保留旧 `cursor` 且绝不阻塞其他源同步**。

### 2.4 入口层 0-LLM 确定性前置降噪与分流（`~/.praxis/sources.toml` + `sources/pipeline.py`）

```toml
[sources.praxis_repo]
adapter = "local_git"
enabled = true
trust = "derived"
repo = "D:/LocalRepository/Praxis"
default_action = "evaluate"

[sources.watch_health]
adapter = "push_only"
enabled = true
trust = "derived"
default_action = "log_only"

[[sources.watch_health.metric_rules]]
metric = "sleep_hours"
op = "lt"                    # lt | le | gt | ge
value = 5.5
action = "evaluate"          # 仅睡眠低于 5.5h 才标为 evaluate，其余静默落盘

[sources.github_notifs]
adapter = "command"
enabled = false
trust = "external_untrusted"
command = ["gh", "api", "notifications"]
timeout_sec = 20
default_action = "log_only"
exclude_patterns = ["\\[bot\\]", "dependabot"]
include_evaluate_patterns = ["@your-handle", "review_requested", "assigned"]

[sources.release_watch]
adapter = "worker"
enabled = false
trust = "external_untrusted"
sandbox_profile = "web_readonly"
spec = "Check latest release notes for Pydantic and Python 3.12 security fixes and emit Signal JSON."
default_action = "evaluate"
```

- **`SourcePipeline` 确定性处理顺序（0 LLM，毫秒级）**：
  1. **信任覆写**：强制用源配置中的 `trust`（未配置源默认 `external_untrusted`）；
  2. **幂等去重**：检查 `~/.praxis/sources/state.json`（`file_lock` + `atomic_write_text`）中该源最近 2,000 条已处理 `external_id` 哈希，命中即跳过；
  3. **敏感词脱敏**：`title` / `summary` 经 `LogStore.redact_text()` 脱敏；
  4. **规则分流**：
     - 命中 `exclude_patterns` 或 `deny_categories` → `drop`（仍记去重键防重复扫）；
     - 命中 `metric_rules` 或 `include_evaluate_patterns` → `evaluate`；
     - 否则落入该源的 `default_action`（`drop / log_only / evaluate`）；
  5. **无损入 WAL**：`log_only` 与 `evaluate` 均写入 `PersonalLog`（`kind = "external_event"`）并立即 `IndexDB.upsert()`。

### 2.5 唯一事实源无损扩展 + 统一查询过滤面（`query_signals`）

彻底避免“整理成统一口径后入库压扁丢结构”和“另造平行数据库/临时队列”两大反模式：

1. **原地平滑扩展 `ExternalEventPayload`（`src/praxis/schemas/log.py`，100% 兼容旧 WAL）**：
   ```python
   class ExternalEventPayload(BaseModel):
       model_config = ConfigDict(extra="forbid", frozen=True)

       kind: Literal["external_event"] = "external_event"
       origin: str = Field(min_length=1, max_length=120)
       summary: str = Field(min_length=1, max_length=16_000)
       url_or_ref: str | None = None
       # M6a 可选统一信号结构字段（旧日志缺省为空，零破坏）
       source_id: str | None = None
       external_id: str | None = None
       category: str | None = None
       title: str | None = None
       tags: list[str] = Field(default_factory=list)
       metrics: dict[str, float] = Field(default_factory=dict)
       attachments: list[AttachmentRef] = Field(default_factory=list)
       route_action: Literal["log_only", "evaluate"] | None = None
   ```
2. **派生 `IndexDB` 统一过滤查询接口（`src/praxis/storage/index_db.py`）**：
   - 在可随时销毁重建的 `.cache/index.sqlite` 的 `events_meta` 表增加轻量结构列（`source_id`、`category`、`route_action`、`payload_json`），保留已有 FTS5 全文索引与时间衰减排序；
   - 暴露**唯一统一查询接口 `IndexDB.query_signals(...)`**：
     - 支持组合过滤：`source_id`、`category`、`trust`、`route_action`（如仅查 `evaluate`）、`tags`、`query`（关键词）、`metric_filter`（如 `("sleep_hours", "lt", 6.0)`）、`since / until`、`after_event_id`（增量游标）、`limit`；
   - **全系统 4 类消费者共享同一查询接口**：
     1. **用户直查**：`praxis signals [--source S] [--category C] [--only-eval] [--days 7] [--query Q]` / 对话 `/signals`；
     2. **主控对话 `ChatEngine`**：新增 Tier-0 只读工具 `query_signals`（与 `read_wiki` / `search_log` 并列），返回命中信号的同时按 `ev.trust` 自动传播 `TaintContext`；
     3. **`DecisionRecommender`（M6b）**：直接调用 `query_signals(route_action="evaluate", after_event_id=last_eval_cursor)` 增量消费，**无需任何冗余的 `pending-signals.json` 文件**；
     4. **隔离 `Worker`**：派发时按需通过同一接口打包与当前 `space`/任务相关的精炼信号作为只读上下文。

---

## 3. Pillar B（M6b）：主动决策推荐面与动态决策边界

### 3.1 核心 Schema（`src/praxis/schemas/decision.py`）

```python
NecessityTrigger = Literal[
    "state_inflection",          # 外部或本地状态发生明确拐点
    "cross_source_conflict",     # 跨源冲突（如体征疲劳 × 高强度日程）
    "deadline_window",           # 截止窗口或停滞事项临近风险点
    "worker_blocked_or_ready",   # 执行器卡住等待拍板 / 产出待验收合入
]
DecisionActionKind = Literal[
    "dispatch_worker",           # 派发隔离 Worker（仍走确定性确认门）
    "merge_worktree",            # 预检并合入已完成的 worktree
    "followup_worker",           # 原地续改指定 worktree
    "update_l1",                 # 更新 L1 活跃事项/优先级/结案
    "manual_only",               # 仅需用户线下行动，选定后记决议
    "defer",                     # 暂缓并设冷却期
]
DecisionStatus = Literal["pending", "accepted", "deferred", "dismissed", "expired"]

class DecisionOption(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str = Field(min_length=1, max_length=16)          # "A" | "B" | "C"
    label: str = Field(min_length=1, max_length=120)
    consequence: str = Field(min_length=1, max_length=240) # 选此项的明确代价或结果
    recommended: bool = False
    action_kind: DecisionActionKind = "manual_only"
    action_args: dict[str, Any] = Field(default_factory=dict)

class DecisionCard(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    decision_id: str                                       # 26-char ULID
    created_at: datetime
    expires_at: datetime
    dedup_key: str = Field(min_length=1, max_length=120)   # 防止同一事项重复推卡
    title: str = Field(min_length=1, max_length=120)
    necessity_trigger: NecessityTrigger
    why_now: str = Field(min_length=1, max_length=500)     # 跨源因果一句说清
    cost_of_inaction: str = Field(min_length=1, max_length=300)
    urgency: Literal["normal", "urgent"] = "normal"
    tainted: bool = False
    source_keys: list[str] = Field(default_factory=list)   # 如 ["watch_health:health"]
    evidence_ids: list[str] = Field(default_factory=list)  # 必须经真实 ID 核验
    options: list[DecisionOption] = Field(min_length=2, max_length=3)
    status: DecisionStatus = "pending"
    chosen_option: str | None = None
    decided_at: datetime | None = None
    decision_note: str | None = None
```

### 3.2 动态决策边界模型（`~/.praxis/decision-boundary.json`，`src/praxis/decisions/boundary.py`）

把“理解我的决策边界”落为可审计、可随时查看和调整的轻量 JSON 结构（走 `file_lock` + `atomic_write_text`）：

```python
class BoundaryRuleStat(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    pattern_key: str             # 如 "github_notifs:repo_activity" 或 "source_id:category"
    accepted_count: int = 0
    dismissed_count: int = 0
    consecutive_dismissals: int = 0
    muted: bool = False
    muted_reason: str | None = None
    cooldown_until: datetime | None = None
    updated_at: datetime

class DecisionBoundaryState(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    focus_mode: bool = False     # True 时为注意力防火墙：仅放行 urgency == "urgent"
    focus_until: datetime | None = None
    max_cards_per_batch: int = Field(default=3, ge=1, le=5)
    auto_mute_after_dismissals: int = Field(default=2, ge=1, le=10)
    last_evaluated_event_id: str | None = None  # IndexDB.query_signals 增量游标
    rules: dict[str, BoundaryRuleStat] = Field(default_factory=dict)
```

- **动态自校准闭环**：
  - 用户采纳（`choose`）某推荐 → `accepted_count += 1`，`consecutive_dismissals = 0`；
  - 用户暂缓（`defer`）→ 对该 `dedup_key` 设默认 24h 冷却，到期前绝不再推；
  - 用户忽略（`dismiss`）→ `dismissed_count += 1`、`consecutive_dismissals += 1`；一旦连续忽略达到 `auto_mute_after_dismissals`（默认 2 次），或用户显式选 `mute` → 自动将对应 `pattern_key` 置为 `muted = True`（并告知可随时 `praxis boundary unmute <key>` 恢复）。

### 3.3 「必要 × 有用」双漏斗推荐引擎（`src/praxis/decisions/recommender.py`）

1. **阶段 1 — 0-LLM 确定性必要度预筛（Fast-Exit）**：
   - 收集三类客观候选输入：
     1. 通过 `IndexDB.query_signals(route_action="evaluate", after_event_id=boundary.last_evaluated_event_id)` 拉取未评估、未被静音的高优信号；
     2. 活跃 worktree 与暂停断点中「有未合入改动且滞留 > 12h」或「处于 paused 等待提权」的 Worker 任务；
     3. L1 `active-state.yaml` 中停滞超 `stale_days` 的 `active_threads` / `pending_loops` / `open_questions`；
     4. 过滤掉已在 `~/.praxis/decisions.json` 存在同 `dedup_key` 且处于 `pending` 或冷却期内的事项。
   - **零触发即停**：若全部候选为空，**0 次 LLM 调用**，直接返回空结果；
   - **专注模式过滤**：若 `focus_mode == True`（且未到 `focus_until`），跳过常规推荐，仅保留 `urgent` 候选（如暂停阻塞的 Worker、明确高危或临期项）。
2. **阶段 2 — 跨源融合合成与硬契约校验**：
   - 将候选信号 + Worker 态势 + L1 黑板 + `00-Me/principles.md` + 已有 `accepted`/`dismissed` 偏好摘要喂给 LLM，输出 0..3 条 `DecisionCardDraft`；
   - **确定性硬核验**：
     - 校验每条草稿的 `necessity_trigger`、`cost_of_inaction`、`options`（2..3 项且至少 1 项可执行）；
     - 校验 `evidence_ids` 仅保留真实存在的 ULID / `task_id` / `external_id`；
     - 任一关联信号含 `external_untrusted` 时强制置位 `card.tainted = True`；
     - 按 `dedup_key` 去重后落盘至 `~/.praxis/decisions.json`，并推进 `boundary.last_evaluated_event_id` 游标。
3. **阶段 3 — 确定性拍板执行器（`src/praxis/decisions/executor.py`）**：
   - 响应 `choose <decision_id> <key>`：
     - `dispatch_worker`：确定性编译 `DispatchPlan`（绝不直接越权静默执行；交由既有确定性确认门 / `ApprovalQueue`）；
     - `merge_worktree`：先跑 `merge_worktree(..., dry_run=True)` 冲突预检，无冲突再按确认执行；
     - `followup_worker`：在原 worktree 上续跑；
     - `update_l1` / `manual_only`：将你的拍板记录为 `trust = "owner"` 的 `human_note` 写入 `PersonalLog` 并立即增量投影 L1。

---

## 4. Pillar C（M6c）：`Channel` 抽象解耦、多模态与多 Worker 焦点切换

### 4.1 「5 进 5 出」Channel 协议模型（`src/praxis/schemas/channel.py`）

- **通道安全与能力元信息（`ChannelMeta`）**：
  - `channel_id: str`（如 `"pc_cli"`、`"mobile_bridge"`）
  - `security_tier: Literal["local_trusted", "remote_relayed"]`
  - `owner_verified: bool`（必须由通道适配层经身份白名单校验；`False` 时严禁执行控制面与主控命令）
  - `supports_streaming: bool = True`
  - `supports_local_tty: bool = False`
  - `remote_allow_host_cmd: bool = False`（默认禁止远程中转通道直接批准宿主机脚本！）
- **5 Inbound Events**（`ChannelInboundEvent` discriminated union on `kind`）：
  1. `UserMessageEvent(kind="user_message", text, attachments)`
  2. `DecisionResponseEvent(kind="decision_response", target_kind: Literal["decision", "approval"], target_id, choice, note)`
  3. `WorkerRelayInputEvent(kind="worker_relay_input", task_id, action: Literal["answer", "followup", "cancel"], text, attachments)`
  4. `ControlActionEvent(kind="control_action", action: Literal["status", "list_targets", "switch_target", "attach_local", "focus_mode", "sync", "flush", "rollback"], args)`
  5. 统一由 `ChannelInboundEnvelope(meta: ChannelMeta, event: ChannelInboundEvent)` 封装入站。
- **5 Outbound Events**（`ChannelOutboundEvent` discriminated union on `kind`）：
  1. `AssistantReplyEvent(kind="assistant_reply", text, is_delta=False, status_hint=None, attachments=[])`
  2. `DecisionCardEvent(kind="decision_card", card: DecisionCard)`
  3. `ApprovalCardEvent(kind="approval_card", ticket: ApprovalTicket, summary_only=False)`
  4. `WorkerStatusEvent(kind="worker_event", task_id, label, phase, summary, approval_id=None, attachments=[])`
  5. `DigestNoticeEvent(kind="digest_notice", title, items)`

### 4.2 统一内核路由器与多 Worker 焦点切换（`src/praxis/channels/router.py`）

`ChannelRouter` 成为所有交互端进入微内核的**唯一正交入口**：

1. **入站鉴权硬门槛**：
   - `meta.owner_verified is False` → 拒绝作为控制指令；若为 `UserMessageEvent` 且配置允许，可降级封装为 `Signal(trust="external_untrusted")` 走 M6a `SourcePipeline`，绝不触碰主控对话或审批队列。
2. **每端独立焦点状态机（`active_target`）**：
   - 维护 `targets_by_channel: dict[str, str]`（默认 `"main"`，可切换至 `"worker:<task_id>"`）；
   - `switch_target("worker:<task_id>")`：校验目标 worktree/任务有效后切换该通道焦点；此后该通道的 `UserMessageEvent`（文字 + 图片/文件附件）自动封装为 `WorkerRelayInputEvent(task_id=...)`，附件经 `BlobStore.stage_for_worker()` 只读投放到目标 worktree 并原地续跑；
   - `switch_target("main")`：一键切回主控连续流，后台 Worker 与 worktree 完整保留；
   - **防串话铁律**：非当前焦点的后台 Worker 产出 `WorkerStatusEvent` 时，必须带明确 `[task_id]` 标签，且**严禁改变该通道当前的 `active_target`**。
3. **URL 自动隔离与多模态预处理**：
   - `UserMessageEvent` 若含 `kind == "url"` 附件（或需要抓取链接正文），绝不作为 `owner` 文本信任，自动经 `web_readonly` 隔离拉取并强制标记 `tainted = True`；
   - 文本 + `AttachmentRef` 在记入 `PersonalLog` 时只写纯文本摘要与 `attachment_id / sha256` 指针，二进制留在 `BlobStore`。
4. **出站安全与脱敏护栏（`_sanitize_outbound`）**：
   - 对 `security_tier == "remote_relayed"` 通道：
     - 所有文本经 `LogStore.redact_text()` 脱敏；
     - `ApprovalCardEvent` 强制设置 `summary_only = True`（截断大段本地私有源码 Diff，只发人话摘要与影响级别）；
     - 收到远程 `DecisionResponseEvent` 企图批准 `host_cmd` 时，若 `meta.remote_allow_host_cmd is False`，确定性拦截并提示“高危宿主机脚本需在本地终端签字”。

### 4.3 `chat.py` 瘦身解耦与异构通道验证

- **抽薄重构**：
  - `src/praxis/channels/cli_channel.py`（`CliChannel`）：承接终端 Rich 渲染、启动横幅（集成待处理 `DecisionCard` + 自治简报 + 待审批票据）与斜杠命令解析，统一转为 `ChannelInboundEnvelope` 交由 `ChannelRouter` 处理；
  - `src/praxis/chat.py` 保留 `ChatEngine` 核心连续流引擎与向后兼容导出，逐步把命令胶水迁入 `channels/`，显著降低单文件复杂度；
- **异构远程通道验证（`src/praxis/channels/bridge.py`）**：
  - 提供极轻的 **JSONL 文件/标准流 `RemoteBridgeChannel`**（零外部网络服务依赖），作为未来接入手机 IM（飞书/Telegram/自建移动端）的标准对接协议样板，并在测试中实测：独立焦点切换、群聊未鉴权拒绝、出站密钥脱敏、`host_cmd` 远程拦截、多模态附件投放 Worker。

---

## 5. 新增 / 扩展 CLI 与主交互流命令总览

| 入口 | 命令 | 职责 |
|---|---|---|
| CLI | `praxis source list` / `praxis sync [source_id]` | 查看已注册信息源与游标状态；执行 Push Inbox + 4 类源增量同步与前置降噪 |
| CLI | `praxis ingest --source <id> ...` | Push 投递单条/批量信号或原始素材（支持 `--metric` 与 `--attach`） |
| CLI | `praxis signals [--source S] [--category C] [--only-eval] [--days 7] [--query Q]` | 按统一口径查询与过滤已整理入库的结构化信号 |
| CLI | `praxis decisions` / `praxis decide <id> <choice>` | 运行或查看「有用 × 必要」主动决策推荐卡并确定性拍板（`A/B/defer/dismiss/mute`） |
| CLI | `praxis boundary list` / `unmute <key>` / `focus <on\|off>` | 查看动态决策边界与静音统计、解除静音、切换专注免打扰模式 |
| 主交互流 | `/sync`, `/signals [args]`, `/decisions`, `/choose <id> <opt>`, `/dnd [on\|off]` | 对话内同步、统一口径查信号、查看并拍板主动推荐、开关注意力防火墙 |
| 主交互流 | `/targets`, `/focus <task_id\|main>`, `/attach-file <path>` | 查看活跃 Worker 与主控列表、自由切换对话焦点、随消息挂载本地图片/文件 |

---

## 6. 分批交付节奏与验收标准（DoD）

每批独立交付、零空壳、全量 `pytest` + `ruff` + `pyright` strict 0 错，用户显式确认后再 `git commit`：

1. **M6a：`Source` 统一信号面 + `BlobStore` + 统一 `query_signals` 读取面**
   - **实测验收**：
     - `BlobStore` 实现 SHA-256 去重、路径安全校验与 `stage_for_worker()`（不污染 `git status`）；
     - 4 种采集形态全通：`LocalGitSourceAdapter`、`CommandSourceAdapter`、`WorkerSourceAdapter`（复用 `WorkerRunner`，强制 `external_untrusted`）、以及 `praxis ingest` / `~/.praxis/inbox/`（含结构化 0-LLM 直通与原始文本 `SignalNormalizer` 归一）；
     - `Signal` 禁止 `trust="owner"`、静态 `sources.toml` 覆写信任级、0-LLM 降噪规则（正则排除 + 数值阈值如 `sleep_hours < 5.5`）与幂等去重精确生效；单源故障保留旧游标且不阻塞其他源；
     - `ExternalEventPayload` 无损保留结构字段，派生 `IndexDB.query_signals(...)` 按来源/类别/标签/数值指标/关键词/游标精准筛选，且主控 `ChatEngine` 的 `query_signals` 只读工具自动传播 `TaintContext`。
2. **M6b：`Decision Recommender` 主动决策推荐面 + 动态决策边界**
   - **实测验收**：
     - 零新信号或开启 `focus_mode`（无 `urgent` 项）时 **0 次 LLM 调用**；
     - 通过 `IndexDB.query_signals(route_action="evaluate", after_event_id=...)` 增量拉取（零冗余 `pending-signals.json`）；
     - 跨源场景实测（如手表低睡眠信号 + L1 高负荷任务，或外部 GitHub 信号 + 活跃 worktree）：产出含 `why_now`、`cost_of_inaction`、`2~3` 可执行选项及真实 `evidence_ids` 的 `DecisionCard`，外部源触发自动标 `tainted=True`；
     - 拍板闭环实测：采纳 `dispatch_worker`/`update_l1` 正常联动；连续 2 次 `dismiss` 自动触发该类 `muted=True` 写入 `decision-boundary.json`，下次同步不再重复打扰，且支持 `unmute` 恢复。
3. **M6c：`Channel` 抽象解耦 + 多模态 + 多 Worker 焦点切换**
   - **实测验收**：
     - `ChannelRouter` 完整跑通 5 进 5 出契约；`CliChannel` 接管终端交互且既有 M1–M5b 全部 94 项测试零回归；
     - 多 Worker 焦点切换实测：`main` → `worker:A`（附带截图附件安全投放到 worktree A 并续跑）→ `worker:B` → `main`；期间后台 Worker A 产出事件带 `[task_A]` 标签提示且**绝不抢占**当前焦点；
     - `remote_relayed` 远程通道安全实测：未通过 `owner_verified` 的群聊消息拒绝控制面执行并降级为 `external_untrusted`；出站自动脱敏密钥并截断私有源码 Diff；远程批准 `host_cmd` 被硬拦截。
