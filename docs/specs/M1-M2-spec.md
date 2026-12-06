# Praxis M1 & M2 详细工程规格书（Engineering Specification）

- **状态**：Approved（审定可开工）
- **覆盖范围**：
  - **M1**：基础配置、Pydantic v2 核心数据契约、`PersonalLog` 分片 JSONL 存储（WAL）、SQLite FTS5 派生检索索引、`PersonalWiki` 只读白名单封装（`wiki_reader.py`）、写入前脱敏钩子、M1 CLI。
  - **M2**：原生异步 `httpx` LLM 客户端、`Log → L1` 增量投影器与确定性 Reducer、`context_packer.py` 主干、无参数 `praxis` 交互式主连续流（含 `read_wiki` / `search_log` 只读工具与退出/切帧自动结算）、慢轨全量重放校准、M2 CLI 与 Tier 1 `pytest` 回归测试矩阵。
- **明确非目标（留待 M3~M5）**：审批门中间件、改写 `PersonalWiki`、`praxis distill`、双态 Worker 调度、7×24 常驻守护进程。

---

## 1. 运行环境与配置规格（`~/.praxis/config.toml`）

### 1.1 运行时硬约定
- **Python 版本**：`>= 3.12`（依赖标准库 `tomllib`、SQLite `>= 3.34` 内置 `fts5` + `trigram` tokenizer、`typing` 新语法）。
- **编码与换行**：全仓所有读写文件显式指定 `encoding="utf-8", newline="\n"`（严禁 Windows 默认 GBK / UTF-8 BOM / CRLF）。
- **原子落盘**：所有可变状态文件（`active-state.yaml`、`distill-queue.json`）一律采用「同目录写临时文件 `*.tmp` → `flush()` + `os.fsync()` → `os.replace()`」原子替换。
- **根目录解析优先级**：环境变量 `PRAXIS_HOME` > 默认 `~/.praxis/`。

### 1.2 `config.toml` 完整 Schema
密钥绝不明文写入 `config.toml`，只存环境变量名：

```toml
[paths]
wiki_dir = "E:/Wiki-Base/PersonalWiki"
log_dir = "E:/Wiki-Base/PersonalLog"

[timezone]
name = "Asia/Shanghai"

[llm.default]
base_url = "https://api.xiaomimimo.com/v1"   # 小米 MiMo 按量付费；若用国内 Token Plan 改为 https://token-plan-cn.xiaomimimo.com/v1
model = "mimo-v2.6-flash"                    # M2 增量投影推荐；重度蒸馏/复杂推理可配 mimo-v2.6-pro
api_key_env = "MIMO_API_KEY"                 # 运行时从 os.environ 读取（sk-... 或 tp-...）
context_window_tokens = 1000000              # 模型输入窗口上限（MiMo-V2.6 为 1M），用于动态计算批预算
timeout_sec = 60.0
max_completion_tokens = 65536                # 64K 上限（MiMo 最大支持 128K，留足思考链与长输出余量防截断）
max_retries = 2
supports_json_schema = false                 # MiMo 官方走 response_format=json_object + System Schema + 本地 Pydantic 严格校验

[projector]
batch_max_events = 100                       # 单微批最大事件条数
batch_context_ratio = 0.10                   # 单微批输入预算占模型上下文窗口比例（10% → 1M 窗口下约 100K tokens ≈ 150,000 chars）
chars_per_token_est = 1.5                    # 中英混排保守字符换算系数：batch_max_chars = int(window * ratio * 1.5)

[l1]
stale_days = 14                              # active_threads / open_questions 连续未触达自动退场天数
warn_char_budget = 6000                      # L1 整体序列化软预算（超限时告警，且主上下文视图层按热度折叠冷项，不硬拒写入）
max_source_logs_per_item = 10                # 单条目溯源 ULID 列表防膨胀截断上限

[search]
half_life_days = 30.0                        # 时间衰减半衰期：λ = ln(2) / half_life_days

[guard]
# 写入 PersonalLog 前的确定性脱敏拦截正则（命中则拒绝写入，除非显式 --force）
deny_patterns = [
  "-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----",
  "\\b(sk|tp|ttp)-[A-Za-z0-9]{20,}\\b",
  "\\b\\d{17}[\\dXx]\\b"                     # 简易身份证号特征示例，可由用户按需扩充
]
```

---

## 2. 核心数据契约精确规格（`src/praxis/schemas/`）

所有模型继承 `pydantic.BaseModel`，统一配置 `model_config = ConfigDict(extra="forbid", frozen=True)`（不可变 + 严禁未声明野字段）。

### 2.1 `LogEvent`（`schemas/log.py`）

单行落盘于 `PersonalLog/events/YYYY-MM.jsonl`。

```python
TrustLevel = Literal["owner", "derived", "external_untrusted"]
EventKind = Literal[
    "human_note",
    "epoch_digest",
    "worker_outcome",
    "external_event",
    "system_audit",
]
```

**五种 `kind` 的判别联合体（Discriminated Union）Payload 精确定义**：

| `kind` | Payload 模型 | 必填字段 | 可选字段 | 典型 `trust` |
| :--- | :--- | :--- | :--- | :--- |
| `human_note` | `HumanNotePayload` | `text: str` (`min_length=1, max_length=32000`) | 无（零手工过渡字段） | `owner` |
| `epoch_digest` | `EpochDigestPayload` | `summary: str` (`min_length=1, max_length=16000`) | `decisions: list[str] = []`, `transcript_ref: str \| None` | `derived` |
| `worker_outcome` | `WorkerOutcomePayload` | `task_id: str`, `backend: str`, `status: Literal["succeeded","failed","aborted_loop","detached_completed"]`, `summary: str` (`max_length=16000`) | `repo: str \| None`, `artifacts: list[str] = []`, `transcript_ref: str \| None` | `external_untrusted` 或 `derived` |
| `external_event` | `ExternalEventPayload` | `origin: str`, `summary: str` | `url_or_ref: str \| None` | `external_untrusted` |
| `system_audit` | `SystemAuditPayload` | `action: str`（如 `auto_evicted` / `rebuild_l1`）, `detail: str` | `related_ids: list[str] = []` | `derived` |

**顶层 `LogEvent` 校验规则（5 个绝对正交永久字段，无人工 `scope` 标签）**：
- `id: str`：26 位合法 ULID 字符串（`^[0-9A-HJKMNP-TV-Z]{26}$`），由写入时生成且全局单调递增；
- `ts: datetime`：必须带时区偏移（`tzinfo is not None`），序列化为 ISO-8601 字符串；
- `kind: EventKind`：必须与 `payload.kind` 一致；
- `trust: TrustLevel`；
- `payload: LogPayload`。

---

### 2.2 `ActiveStateL1`（`schemas/state.py`）

落盘于 `~/.praxis/active-state.yaml`。

**存储态与视图态分离原则（不设源码硬条数常量）**：
- **投影存储态**不按拍脑袋的条数上限（如 7 条/5 条）硬拒收新项，也不做会破坏投影连续性的提前物理 LRU 踢除；自然收敛只靠**显式闭环**与**确定性时间衰减**（`expires_at` / `stale_days`），全部参数由 `config.toml` `[l1]` 段配置；
- **主上下文加载视图层**负责控制注入体积：若序列化长度超出 `warn_char_budget`，存储层照常保留完整状态并输出 `warning`，加载进主 Epoch 时按 `last_touched` 展开最热项、其余折叠为单行 `id: title` 索引提示。

**四槽位正交边界与 ID 命名规范**：
- `active_threads[].id`（`^thr_[a-z0-9_]{2,36}$`）：**球在自己手里**的推进中/卡点行动主线；
- `pending_loops[].id`（`^loop_[a-z0-9_]{2,36}$`）：**球在外部**的等待回调闭环（不受 `stale_days` 自动清理误杀）；
- `transient_constraints[].id`（`^con_[a-z0-9_]{2,36}$`）：带明确过期日的短期边界条件；
- `open_questions[].id`（`^q_[a-z0-9_]{2,36}$`）：无执行步骤、待想透后沉淀进知识库的开放思考问题。

**槽位模型精确定义**：
```python
class ActiveThread(BaseModel):
    id: str                          # ^thr_[a-z0-9_]{2,36}$
    title: str                       # 1..80 chars
    status: Literal["active", "blocked"]   # 严格与 pending_loops 正交，不含 waiting_external
    state: str                       # 1..280 chars（当前具体进展/卡点）
    next_action: str                 # 1..200 chars
    last_touched: date
    owner_locked: bool = False       # 若由 trust="owner" 明确设定，防 external_untrusted 覆盖
    source_logs: list[str]           # 非空，最多保留最新 max_source_logs_per_item 条 ULID

class PendingLoop(BaseModel):
    id: str                          # ^loop_[a-z0-9_]{2,36}$
    waiting_for: str                 # 1..200 chars
    check_after: date
    source_logs: list[str]

class TransientConstraint(BaseModel):
    id: str                          # ^con_[a-z0-9_]{2,36}$
    content: str                     # 1..240 chars
    expires_at: date                 # 必填 TTL，到期确定性驱逐
    trust: TrustLevel                # 用于信任降级保护
    source_logs: list[str]

class OpenQuestion(BaseModel):
    id: str                          # ^q_[a-z0-9_]{2,36}$
    question: str                    # 1..240 chars
    last_touched: date
    source_logs: list[str]

class ActiveStateL1(BaseModel):
    schema_version: Literal[1] = 1
    updated_at: datetime
    last_log_cursor: str | None = None
    active_threads: list[ActiveThread] = []
    pending_loops: list[PendingLoop] = []
    transient_constraints: list[TransientConstraint] = []
    open_questions: list[OpenQuestion] = []
```

---

### 2.3 `DeltaOp` 联合体（LLM Projector 唯一合法输出，共 9 个原语）

```python
class UpsertThreadOp(BaseModel):
    op: Literal["upsert_thread"]
    id: str
    title: str
    status: Literal["active", "blocked"]
    state: str
    next_action: str
    source_log_id: str

class CloseThreadOp(BaseModel):
    op: Literal["close_thread"]
    id: str
    resolution: str                  # 1..240 chars
    distill_worth: bool = False
    source_log_id: str

class TouchThreadOp(BaseModel):
    op: Literal["touch_thread"]
    id: str
    source_log_id: str

class UpsertLoopOp(BaseModel):
    op: Literal["upsert_loop"]
    id: str
    waiting_for: str
    check_after: date
    source_log_id: str

class CloseLoopOp(BaseModel):
    op: Literal["close_loop"]
    id: str
    resolution: str
    source_log_id: str

class AddConstraintOp(BaseModel):
    op: Literal["add_constraint"]
    id: str
    content: str
    expires_at: date
    source_log_id: str

class RemoveConstraintOp(BaseModel):
    op: Literal["remove_constraint"]
    id: str
    source_log_id: str

class UpsertQuestionOp(BaseModel):
    op: Literal["upsert_question"]
    id: str
    question: str
    source_log_id: str

class ResolveQuestionOp(BaseModel):
    op: Literal["resolve_question"]
    id: str
    answer_summary: str
    distill_worth: bool = False
    source_log_id: str

DeltaOp = Annotated[
    UpsertThreadOp | CloseThreadOp | TouchThreadOp |
    UpsertLoopOp | CloseLoopOp |
    AddConstraintOp | RemoveConstraintOp |
    UpsertQuestionOp | ResolveQuestionOp,
    Field(discriminator="op"),
]

class ProjectionBatchOutput(BaseModel):
    ops: list[DeltaOp] = []
    skipped_log_ids: list[str] = []  # 显式声明 NOOP 跳过的日志 ID，便于审计覆盖率
```

### 2.4 `DistillCandidate`（`~/.praxis/distill-queue.json`，衔接 M3）
```python
class DistillCandidate(BaseModel):
    candidate_id: str                # ULID
    created_at: datetime
    origin_kind: Literal["closed_thread", "resolved_question"]
    origin_id: str                   # 原 thr_* 或 q_*
    title_or_question: str
    resolution: str
    source_logs: list[str]           # 完整证据链指针
    consumed: bool = False           # M3 蒸馏消费后置 True
```

---

## 3. M1 存储与索引层详细规格（`src/praxis/storage/`）

### 3.1 `LogStore`（`storage/log_store.py`）

**核心接口签名**：
```python
class LogStore:
    def __init__(self, log_dir: Path, tz: ZoneInfo, deny_patterns: list[str] = []) -> None: ...
    def append(self, event: LogEvent, *, force: bool = False) -> Path: ...
    def read_after(
        self,
        cursor: str | None,
        *,
        limit: int = 100,
        max_chars: int = 150_000,
    ) -> list[LogEvent]: ...
    def read_range(self, since: datetime, until: datetime | None = None) -> list[LogEvent]: ...
    def latest_id(self) -> str | None: ...
    def iter_all(self) -> Iterator[LogEvent]: ...
```

**关键实现约束**：
1. **分片文件路由**：按 `event.ts.astimezone(self.tz).strftime("%Y-%m")` 定位至 `events/YYYY-MM.jsonl`，目录不存在时自动创建。
2. **脱敏拦截钩子**：`append()` 在落盘前对 `payload` 的全部文本字段运行 `deny_patterns` 正则匹配；命中且 `force=False` 时抛出 `SensitiveDataBlockedError(matched_rule)`，CLI 以退出码 `3` 中止，**绝不落盘**。
3. **O(1) 追加与损坏检测**：以 `"a"` 模式追加单行 `event.model_dump_json() + "\n"` 并 `flush()`；读取时若遇到非法 JSON 行，抛出 `CorruptedLogLineError(file_path, line_no, raw_excerpt)`，**绝不静默跳过**。
4. **`read_after()` 精确跳读**：
   - 将 `events/YYYY-MM.jsonl` 按文件名升序排列；
   - 若 `cursor` 非空，从 ULID 前 10 位解码毫秒时间戳算出起始月份，**跳过早于 `cursor_month - 1 个月` 的历史分片**（留 1 个月缓冲防跨时区边界）；
   - 仅收集 `event.id > cursor` 的事件；累计字符数达到 `max_chars` 或条数达到 `limit` 时截断返回（但保证**至少返回 1 条**，防单条超长事件死锁游标）。

### 3.2 `IndexDB`（`storage/index_db.py`）

**为何选用 `tokenize='trigram'`**：SQLite 默认 `unicode61` 按空格分词，无法匹配无空格中文词组（如 `"报表慢查询"`）。Python 3.12+ 内置 SQLite FTS5 原生自带 `trigram` tokenizer，**零第三方 C 扩展依赖**，对任意 `≥ 3` 字符中英文子串精确索引；对于 `1~2` 字符短查询，自动降级走 `events_meta.searchable_text LIKE '%q%'`（个人规模数万条事件下 `< 15ms`）。

**精确 SQLite DDL**：
```sql
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS events_meta (
    id TEXT PRIMARY KEY,             -- ULID（天然按时间排序）
    ts_epoch REAL NOT NULL,          -- Unix 秒时间戳（用于时间衰减计算）
    kind TEXT NOT NULL,
    trust TEXT NOT NULL,
    searchable_text TEXT NOT NULL,   -- 抽取后的纯文本（供 1~2 字 LIKE 兜底与展示）
    raw_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_ts ON events_meta(ts_epoch DESC);
CREATE INDEX IF NOT EXISTS idx_events_trust ON events_meta(trust);

CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(
    id UNINDEXED,
    searchable_text,
    tokenize = 'trigram'
);
```

**检索打分公式（`search()`）**：
1. 候选召回（FTS5 `bm25(events_fts)` 取绝对值归一化至 $(0, 1]$，或短词 `LIKE` 兜底取 `0.5`）；
2. 时间衰减因子：$d(\Delta t) = \exp\left(-\frac{\ln 2}{H} \cdot \Delta t_{\text{days}}\right)$，默认 $H = 30.0$；
3. 信任权重：$w(\text{owner}) = 1.0,\; w(\text{derived}) = 0.8,\; w(\text{external\_untrusted}) = 0.5$；
4. 最终得分：$\text{score} = \text{norm\_bm25} \cdot d(\Delta t) \cdot w(\text{trust})$，按 `score DESC` 返回 Top-K。

**索引自愈原则**：`praxis log` 写入成功后尝试增量 upsert 索引；若 `.cache/index.sqlite` 缺失或版本不匹配，`praxis search` 自动触发一次静默 `rebuild()`，确保随时删 `.cache/` 无任何副作用。

### 3.3 `WikiReader`（`storage/wiki_reader.py`，M1 交付的 Tier 0 只读封装）

物理隔离 `PersonalWiki` 的只读访问层，严禁任何写操作与路径穿越：

```python
class WikiReader:
    def __init__(self, wiki_dir: Path) -> None: ...
    def load_resident_files(self) -> dict[str, str]:
        """读取常驻层：AGENTS.md、00-Me/profile.md、00-Me/principles.md（缺失文件返回空串不崩溃）。"""
    def read_file(self, rel_path: str, *, max_chars: int = 32_000) -> str:
        """按相对路径只读拉取 PersonalWiki 内任意 .md 文件（如 10-Topics/personal-agent/_index.md）。"""
```

**安全硬约束**：
- 解析后路径 `target = (wiki_dir / rel_path).resolve()` 必须满足 `target.is_relative_to(wiki_dir.resolve())`，否则直接抛出 `PathTraversalError`；
- 禁止读取 `.git/` 与 `.obsidian/` 内部目录；默认仅允许 `.md` 后缀文件。

---

## 4. M2 极薄原生异步 LLM 适配层规格（`src/praxis/llm/client.py`）

原生采用 `httpx.AsyncClient`（`async def`），M4/M5 接入并发 Worker 与常驻守护进程时零翻修；CLI 层仅用 `asyncio.run()` 调用：

```python
class LLMUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0

class LLMResult(BaseModel, Generic[T]):
    parsed: T
    raw_text: str
    usage: LLMUsage

class ToolCall(BaseModel):
    id: str
    name: str
    arguments_json: str

class ChatTurnResult(BaseModel):
    content: str
    tool_calls: list[ToolCall] = []
    usage: LLMUsage

class LLMClient:
    async def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.0,
    ) -> LLMResult[T]: ...

    async def chat_turn(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
    ) -> ChatTurnResult: ...
```

**两级解析与重试容错**：
1. 若 `config.supports_json_schema == True`，发 `response_format={"type": "json_schema", "json_schema": {"name": ..., "schema": response_model.model_json_schema(), "strict": True}}`；否则发 `response_format={"type": "json_object"}` 并在 System Prompt 末尾附精简 JSON Schema；
2. 收到响应后先直接 `response_model.model_validate_json(raw)`；若失败，尝试正则提取 ` ```json ... ``` ` 围栏块再校验；
3. 若仍触发 `ValidationError`（如字段缺失或非法 ID 格式），将 Pydantic 报错摘要作为追问消息附加重发，最多重试 `max_retries`（默认 2）次；
4. 全部失败抛出 `LLMProjectionError`（上层 Projector 绝不推进 `last_log_cursor`）。

---

## 5. M2 确定性 Reducer 精确规格（`src/praxis/memory/reducer.py`）

Reducer 是**纯函数（无文件 IO、无网络 IO、无 `datetime.now()` 隐式依赖）**，签名如下：

```python
class RejectedOp(BaseModel):
    op: DeltaOp
    reason: str                      # 如 "invalid_source_log_id" | "untrusted_cannot_override_owner" | "target_not_found"

class ReduceResult(BaseModel):
    new_state: ActiveStateL1
    applied_ops: list[DeltaOp]
    rejected_ops: list[RejectedOp]
    distill_candidates: list[DistillCandidate]
    audit_events: list[LogEvent]     # 例如自动驱逐长期未触达项时产生的 system_audit 事件
    warnings: list[str]              # 例如超 warn_char_budget 或 pending_loops 过 check_after 的复核提醒

def reduce_state(
    state: ActiveStateL1,
    ops: list[DeltaOp],
    batch_events: list[LogEvent],
    *,
    now: datetime,
    stale_days: int = 14,
    warn_char_budget: int = 6000,
    max_source_logs_per_item: int = 10,
) -> ReduceResult: ...
```

### 五条不可违背的确定性不变式（执行顺序固定）

1. **不变式 1：证据锚点强校验**
   - 建立 `event_map = {e.id: e for e in batch_events}`；
   - 任何 `op.source_log_id not in event_map` → 立即拒收进 `rejected_ops(reason="invalid_source_log_id")`（杜绝模型编造 Log ID）。
2. **不变式 2：信任降级保护**
   - 设 `ev = event_map[op.source_log_id]`；
   - 若 `ev.trust == "external_untrusted"`：
     - 禁止执行 `CloseThreadOp`、`RemoveConstraintOp`；
     - 禁止通过 `UpsertThreadOp` 覆写 `owner_locked == True` 的线程，禁止覆盖 `trust == "owner"` 的 `TransientConstraint`；
     - 违规操作一律拒收进 `rejected_ops(reason="untrusted_cannot_override_owner")`。
3. **不变式 3：按 ID 字段级局部合并（防丢状态、不硬拒新项）**
   - 执行前先按 `Close/Remove/Resolve` → `Touch/Upsert/Add` 排序确保同批操作语义一致；
   - `UpsertThreadOp`：若 `id` 已存在，更新 `title/status/state/next_action/last_touched`，将 `source_log_id` 去重追加到 `source_logs` 并保留最新 `max_source_logs_per_item` 条；**绝不触碰其他未提及的线程**；若 `ev.trust == "owner"` 则置 `owner_locked = True`。若 `id` 不存在则直接新增，**不因条数硬上限拒收**。
   - `TouchThreadOp`：若 `id` 不存在则拒收（`target_not_found`）；存在则刷新 `last_touched` 并追加 `source_log_id`。
   - `CloseThreadOp` / `ResolveQuestionOp`：若 `id` 不存在则拒收（`target_not_found`）；存在则移出对应槽位；若 `distill_worth == True`，生成一条 `DistillCandidate`（携带该条目完整的历史 `source_logs` + 本次 `source_log_id`）。
4. **不变式 4：确定性时间衰减 GC 与到期复核提醒**
   - `transient_constraints`：凡 `expires_at < now.date()` 直接驱逐；
   - `active_threads` & `open_questions`：凡 `(now.date() - last_touched).days > stale_days` 自动移出，并构造一条 `LogEvent(kind="system_audit", trust="derived", payload=SystemAuditPayload(action="auto_evicted", detail=f"Item {item.id} stale > {stale_days}d", related_ids=[item.id]))` 放入 `audit_events`；
   - `pending_loops`：**不因 `stale_days` 误删**；凡 `check_after <= now.date()`，向 `warnings` 追加一条复核提醒。
5. **不变式 5：游标原子推进与软体积预算告警**
   - 若 `batch_events` 非空，将 `new_state.last_log_cursor` 推进至 `batch_events[-1].id`；`new_state.updated_at = now`；
   - 若序列化后的 YAML 长度超过 `warn_char_budget`，写入一条非阻断 `warning`（提示清理，主上下文加载视图层按热度折叠冷项，存储态保持完整不丢数据）。

---

## 6. M2 Projector 增量投影与慢轨重放规格（`src/praxis/memory/projector.py`）

### 6.1 增量微批循环（`async def project_incremental`）
1. 从 `StateStore` 加载当前 `ActiveStateL1`（不存在则初始化空状态）；
2. 循环执行（最多 `max_batches` 轮，防异常无限拉取）：
   - 计算单批字符预算 `batch_max_chars = int(context_window_tokens * batch_context_ratio * chars_per_token_est)`，调用 `log_store.read_after(state.last_log_cursor, limit=batch_max_events, max_chars=batch_max_chars)`；
   - 若返回空列表，结束循环；
   - 拼装投影 Prompt：
     - **System Prompt**（极简声明式）：只给 4 条铁律——① 只做增量状态变更（无关流水放 `skipped_log_ids`）；② **实体对齐铁律：优先复用当前 L1 中已有的 `id` 更新，绝不为同一事项另起新 `id`**；③ 所有 `source_log_id` 必须原样复制输入中的 ULID；④ 严格遵守各槽位字数与 ID 正则；
     - **User Prompt**：上半段为当前 `ActiveStateL1` 的精简 YAML（重点露出全部已有 `id + title + state`）；下半段为本批事件按 `[ULID | 时间 | trust | kind] 文本` 格式化的清单；
   - `await llm_client.complete_json(..., response_model=ProjectionBatchOutput)`；
   - 调用 `reduce_state(...)`；
   - **分级处理 `rejected_ops`（防抄错 ULID 导致静默漏更新）**：
     - 若存在**模型手滑类拒收**（`invalid_source_log_id` / `target_not_found`），在落盘前将拒收明细反馈给 LLM **原地修正重试 1 次**并重新调用 `reduce_state`；若仍失败则跳过并输出醒目 `warning`；
     - 若为**安全/越权类拒收**（`untrusted_cannot_override_owner`），绝不重试，直接硬拦截并写入一条 `system_audit` 审计事件；
   - 若非 `dry_run`：原子写盘 `new_state` → 追加 `distill_candidates` → 若产生 `audit_events`（如僵尸驱逐或越权拦截），写入 `LogStore`（注意：**系统产生的 `system_audit` 审计事件不反向触发下一轮无意义投影**，读取投影批次时直接跳过 `kind == "system_audit"`）。

### 6.2 慢轨全量重放校准（`async def rebuild_l1(days=14, apply=False)`）
1. 读取磁盘现有 `old_state`（若存在）；
2. 构造空白 `seed_state`（但保留 `old_state.pending_loops` 中 `check_after >= now.date()` 的跨周期外部等待锚点，防止 14 天前的长期外部等待被误清）；
3. 调用 `log_store.read_range(since=now - timedelta(days=days))`，按相同微批大小顺序跑完 `Projector + Reducer`，得到 `rebuilt_state`（且游标对齐至 `log_store.latest_id()`）；
4. 计算并渲染 `old_state` vs `rebuilt_state` 的逐槽位结构化 Diff（新增项 / 移除项 / 状态文案变更项）；
5. 默认 `apply=False` 只预览不改盘；传入 `--apply` 时原子覆写 `active-state.yaml` 并记一条 `system_audit(action="rebuild_l1")` 事件。

---

## 7. M2 上下文装配器与 `praxis` 交互式主入口规格

### 7.1 `context_packer.py`（主干前移至 M2，零重构债）
提供永久函数 `pack_main_epoch_prefix(wiki_reader, state_l1, tail_logs, warn_char_budget) -> str`：
1. 固定拼装顺序（**绝对稳定前缀以保 KV-Cache**）：
   - `Base Kernel System Prompt`（唯一总幕僚长契约 + 只读工具调用指引）
   - `PersonalWiki/AGENTS.md`（顶层知识地图）+ `00-Me/profile.md` + `00-Me/principles.md`
   - `ActiveStateL1` 序列化视图（若长度超出 `warn_char_budget`，按 `last_touched` 倒序保留最热主线详情，其余冷项折叠为单行 `id: title` 索引提示）
   - 若存在少量未投影尾随 Log（`≤ 5` 条），附于前缀末尾实现 *Read-Your-Own-Writes*。

### 7.2 无参数 `praxis` 交互式连续流入口（`src/praxis/chat.py`）
直接运行 `praxis`（不带子命令）进入永久主交互流（M2 为纯只读版，M3/M4 增量挂载审批批复与 Worker 派发，无需重写主循环）：
- **挂载的只读工具（Tier 0 `tool_readonly`，零写风险）**：
  1. `read_wiki(rel_path: str)`：调用 `WikiReader.read_file`，支持按需两级查阅 `_index.md` 与具体笔记；
  2. `search_log(query: str, days: int = 30, limit: int = 8)`：调用 `IndexDB.search`，支持按需检索历史流水。
- **内置 3 个极简控制指令**：
  - `/status`：现场展示 `L1` 四槽位与当前 Epoch 累计字符占用；
  - `/flush`：显式触发一次**提前顺序 Epoch 轮换**（保存 transcript → 结算 `epoch_digest` 进 `PersonalLog` → 运行 `Projector` 更新 `L1` → 用最新 `L1 + 末尾 K=3 轮重叠尾消息` 重建干净新 Epoch）；
  - `/exit`（或 `Ctrl+D`）：优雅结算退出——将本帧逐字原稿落盘 `PersonalLog/transcripts/YYYY-MM-DD_<ulid>.md`，调 LLM 结算一条 `EpochDigestPayload` 写入 `PersonalLog/events/YYYY-MM.jsonl`，并自动运行一次 `project_incremental` 更新 `L1`（若本帧为空对话则静默退出，不产生空日志）。

---

## 8. CLI 命令接口精确规格（`src/praxis/cli.py`）

**统一退出码约定**：
- `0`：正常成功；
- `2`：参数错误 / Schema 校验失败 / 配置缺失；
- `3`：触发脱敏合规拦截（`SensitiveDataBlockedError`）；
- `4`：LLM API 网络错误或重试耗尽（本地状态与游标保证零污染）。

| 命令 | 关键参数与选项 | 行为与输出 |
| :--- | :--- | :--- |
| `praxis`（无子命令） | 无 | **永久交互式主入口**（M2 只读版：挂载 `00-Me + L1 + read_wiki + search_log`，支持 `/status` `/flush` `/exit`，退出自动落盘 transcript + `epoch_digest` + 更新 `L1`） |
| `praxis init` | `[--wiki-dir] [--log-dir]` | 创建 `~/.praxis/config.toml`、`active-state.yaml`、`PersonalLog/` 目录及 `.gitignore`，若 `PersonalLog` 无 `.git` 则自动 `git init` |
| `praxis log <text>` | `--force` | 过脱敏钩子 → 生成 ULID 追加 5 字段事件进 `events/YYYY-MM.jsonl` → 增量更新 SQLite FTS5 → 输出新事件 ULID |
| `praxis index rebuild` | 无 | 删除并从全部 `events/*.jsonl` 重建 `.cache/index.sqlite`，输出索引条数与耗时 |
| `praxis search <query>` | `--days 30`、`--trust`、`--limit 10`、`--json` | 走 FTS5 `trigram`（短词走 `LIKE`）+ 时间衰减 + 信任加权排序，用 `rich` 表格输出 |
| `praxis project` | `--dry-run`、`--max-batches 5` | `asyncio.run` 消费未投影增量 Log 更新 `L1`，输出本批 `applied / rejected / skipped` 计数、新增蒸馏候选数与警告 |
| `praxis rebuild-l1` | `--days 14`、`--apply` | `asyncio.run` 全量重放最近 N 天 Log，渲染与当前 `L1` 的结构化 Diff；带 `--apply` 才落盘 |
| `praxis status` | `--json` | 用 `rich` 展示当前 `L1` 四槽位、`last_log_cursor`、距最新 Log 的未投影积压条数及字符预算占比 |

---

## 9. 自动化测试矩阵（`tests/`，M1 & M2 必过验收门）

所有测试纯离线可跑（M2 使用确定性异步 `FakeLLMClient` 注入结构化输出与故障场景，零真实 API 费用）：

| 测试文件 | 必测用例清单（共 20 项） |
| :--- | :--- |
| `tests/test_schemas.py` | 1. 5 种 `LogEvent` Payload 判别联合体合法校验（含 `WorkerOutcomePayload.repo` 可选绑定）；<br>2. 非法 ULID / 缺时区 `ts` / 非法 `thr_` ID / 未声明野字段（`extra="forbid"`）必抛 `ValidationError`；<br>3. `HumanNotePayload` 空文本或超 32000 字必抛 `ValidationError`。 |
| `tests/test_log_store.py` | 4. 跨月份时间戳自动落入不同 `YYYY-MM.jsonl` 分片且编码为 UTF-8 无 BOM + LF；<br>5. 脱敏正则命中私钥/身份证号时拒绝落盘，带 `force=True` 放行；<br>6. 文件末行损坏 JSON 必抛 `CorruptedLogLineError`；<br>7. `read_after(cursor)` 精确跳读且在单条超长事件下仍返回 1 条防游标死锁。 |
| `tests/test_index_db.py` | 8. 中文无空格子串（如 `"报表慢查询"`、`"控制"`）检索命中（验证 `trigram` + 短词 `LIKE` 兜底）；<br>9. 时间衰减与信任权重排序验证（近期 `owner` 严格排在远期或 `external_untrusted` 之前）；<br>10. 删除 `.cache/index.sqlite` 后 `rebuild()` 100% 恢复原结果。 |
| `tests/test_wiki_reader.py` | 11. `load_resident_files()` 正确加载 `00-Me/` 与 `AGENTS.md`，缺失文件降级为空串；`read_file("../secret.md")` 与 `.git/` 路径穿越必抛 `PathTraversalError`。 |
| `tests/test_reducer.py` | 12. 更新线程 A 时，未提及的线程 B 原样保留（防静默丢状态）；<br>13. 伪造不存在的 `source_log_id` 被拒收进 `rejected_ops`；<br>14. `external_untrusted` 企图关闭线程或覆写 `owner` 约束被硬拒收；<br>15. 过期 `transient_constraints` 自动驱逐，超 14 天未 `TOUCH` 线程自动驱逐并产生 `system_audit` 事件；<br>16. 超出 `warn_char_budget` 时照常落盘不拒收新项但吐出非阻断 warning；`pending_loops` 超过 `check_after` 触发复核 warning 且不被 `stale_days` 误删；<br>17. `CloseThread(distill_worth=True)` 正确生成携带完整历史 `source_logs` 的 `DistillCandidate`。 |
| `tests/test_projector.py` | 18. LLM 返回半合法 JSON 或抄错 `source_log_id` 触发带错误提示的原地修正重试并恢复成功；重试耗尽时 JSON 异常不推进游标，越权拒收不重试直接记审计；<br>19. 重复运行 `praxis project` 严格幂等；`rebuild-l1` 默认 `--dry-run` 不改盘、带 `--apply` 保留未过期长期 `pending_loops` 并原子写盘。 |
| `tests/test_chat_loop.py` | 20. 模拟多轮交互 + 只读工具调用（`read_wiki` / `search_log`）+ `/flush` 与 `/exit`，验证 transcript 落盘、`epoch_digest` 写入 `PersonalLog` 及 `L1` 自动更新；空对话退出不写垃圾日志。 |
