# 02. 四层流式记忆与 Log 投影引擎

## 1. 核心范式：无会话连续流 × 隐式物理上下文帧（Epoch）

常态化 7×24 待命的 Personal Harness **在用户交互层不存在“新建会话 / 结束会话”概念**——交互形态是一条跨越数月的单向连续事件流；但底层 LLM 只能接收有限且高填充退化的上下文窗口。

Praxis 借用 **TCP（逻辑无界字节流 vs 物理有界数据帧）** 与 **Flink 流计算窗口** 思想，彻底解耦逻辑连续性与物理窗口：
- **绝不依赖无限长单线程滚动摘要**（规避有损压缩的级联退化与伪事实固化）；
- **常驻的是确定性守护进程与外部持久化状态，LLM 推理上下文是按需分页装载、周期无感轮换的物理帧（Epoch）**。

### 唯一活跃 Epoch 铁律（防变相回归多会话）
- **在任意时刻，主交互流有且仅允许存在 1 个活跃物理 Epoch**（只做时间上的串行轮换，绝不并行分叉）；
- 日常轻量流程微调在当前 Epoch 内直接通过自然语言指令或按需调用 `Skill` 完成，不切 Epoch、不切人格；
- 凡是需要切换独立专家角色、彻底隔离旧上下文或绑定重型工程现场的诉求，一律派生 `Ephemeral Worker`（支持后台托管或前台直连交互），绝不另开平行的第二个主 Epoch。

### 物理上下文帧（Epoch）的三种轮换条件
1. **静默裂口切帧（Idle-Gap Rotation / Flink Session Window）**
   - 交互流连续静默满 $\Delta t_{\text{idle}}$（如 20~30 分钟）→ 后台异步投影本波交互进 `L1`，并静默销毁旧物理 Epoch。
   - 下次交互到达时，毫秒级开启全新干净 Epoch，装载：`Base Kernel + 00-Me + 最新 L1 + 最近 K 轮重叠尾消息（Overlap Tail，保持语感不断裂）`。
2. **高水位硬切帧（Token Watermark Rotation）**
   - 面对连续数小时无静默的高强度深度探讨，设安全水位线（上下文上限的 50%~60%）：
     - **水位线以下**：冻结 Epoch 前缀不动，一路尾部追加，100% 吃满 KV-Cache 命中率；
     - **触碰水位线**：执行 Checkpointing Rotation——投影更新 `L1`，以 `最新 L1 + 末尾 K 轮重叠尾消息` 无感开启新 Epoch，丢弃旧帧前 90% 历史（已完整留存于 `L2 Log`）。
3. **显式提前顺序轮换（Manual Flush & Rotate）**
   - 当主交互流已深聊多轮但未达自动水位线、用户准备彻底切换至全新重度话题时，可显式触发提前顺序轮换（类似数据库手动 `CHECKPOINT`）：立即结算旧帧投影进 `L1` 并销毁旧帧，顺序开启下一个唯一主 Epoch。

---

## 2. 四层分级记忆模型（流态分离 + 遗忘动力学）

将「遗忘」降维为**不晋升 + 检索时间衰减**，避免物理误删焦虑与检索噪音污染：

| 层级 | 名称与同构 | 存储内容 | 时间常数 / 遗忘机理 | 上下文加载方式 |
| :--- | :--- | :--- | :--- | :--- |
| **L0** | **瞬时工作内存**（CPU 寄存器） | 当前活跃物理 Epoch 内的交互、局部推理链 | 分钟~小时：Epoch 轮换即销毁 | 本帧独占 |
| **L1** | **实时状态黑板**（状态向量 $x(t)$） | 当前活跃主线、异步挂起闭环、短期约束、高热未决问题 | 天~周：事件闭环或 TTL 到期由确定性代码自动驱逐 | **每个新 Epoch 开头必载**（≤ 1.5k tokens） |
| **L2** | **外部时间流 `PersonalLog`**（WAL / ODS 流水） | 不可变语义事实事件（人写记录、Epoch 结算摘录、Worker 成果、外部事件） | 永不物理删除；检索排序乘指数时间衰减 $e^{-\lambda \Delta t}$ | 绝不全量载入；按需时间窗/索引抽读 |
| **L3** | **长期主权库 `PersonalWiki`**（慢变真值态 / 维表） | 纯用户主体（`00-Me/`）、长期领域沉淀（`10-Topics/`）、认知孵化（`20-Inbox/`） | $\tau \to \infty$：不由时间淘汰，只由**新证据冲突**触发就地覆写或删除（Git 保留历史） | 仅 `00-Me` + 地图常驻；`Topics` 两级索引按需查 |

---

## 3. `PersonalLog` 物理形态与数据边界

`PersonalLog` 独立于 `PersonalWiki` 存放（物理隔离，避免流态互相污染），采用 **分片纯文本 JSONL + 可重建派生索引 + 人本位随笔分离**：

```text
PersonalLog/
├── events/
│   └── YYYY-MM.jsonl         # ★ 唯一事实源（WAL）：按月分片，纯文本，一行一不可变事件
├── journals/                 # （可选）写给人自己看的长随笔 Markdown，仅向 events/ 写引用指针
├── transcripts/              # （冷档）逐字长对话原稿与底层工具 Trace，不参与日常投影/蒸馏
└── .cache/
    └── index.sqlite          # ★ 纯派生检索索引（进 .gitignore，随时可 1 秒从 events/ 全量重建）
```

### 流水颗粒度红线
- **严禁进入 `events/`**：底层工具的原始调试 Trace（如几十次 `grep`/编译报错原文、流式 Token）——放进 `transcripts/` 或运维日志按天滚动清理；
- **唯一主角（语义事实事件）**：用户主动输入原话、Epoch 切帧结算出的高保真摘录（带 `transcript_ref` 指针）、后台 Worker 结构化交付结论、**前台直连交互式 Worker 结束时经 Exit Hook Squash Merge 归流的语义摘录**、以及关键外部状态变动。

### 单条事件最小正交 Schema（5 字段）
```json
{
  "id": "01JEX9K2M...",
  "ts": "2026-12-07T01:38:26+08:00",
  "kind": "human_note | epoch_digest | worker_outcome | external_event | system_audit",
  "trust": "owner | derived | external_untrusted",
  "payload": {
    "summary": "...",
    "ref": "transcripts/2026-12-07_01.md"
  }
}
```
- **ULID (`id`)**：自带毫秒有序时间戳且全局唯一，跨设备离线写入后按行去重排序即可零冲突合并；
- **信任等级 (`trust`)**：安全生死线——`owner`（最高权威） > `derived`（冲突时无条件让步） > `external_untrusted`（强制隔离，防恶意 Prompt Injection 经由 Log 持久化潜伏并在离线蒸馏时毒化 `PersonalWiki`）；
- **零手工标签负担**：顶层不设易腐烂的人工 `scope` 标签，也不从终端 `cwd` 盲猜项目归属；仅在 100% 明确绑定仓库的 `WorkerOutcomePayload` 内部保留可选 `repo` 字段。

---

## 4. `Log → L1` 投影算子：固定槽位 × 增量原语 × 确定性 Reducer

严禁让 LLM 每次读流水“全文重写” L1 文档（必然导致静默丢状态、状态膨胀或无根幻觉）。投影算子拆分为四步闭环：

### 4.1 正交状态空间 Schema（时间/闭环收敛 + 强溯源 + 视图软预算）
存储态不设拍脑袋的条数硬拒收（避免拒收新急事或提前踢出导致投影断链）；自然收敛依靠显式闭环与时间衰减（`expires_at` / `stale_days`），超出 `warn_char_budget` 时仅在主上下文加载视图层按热度折叠冷项并告警：
```yaml
updated_at: 2026-12-07T01:45:00+08:00
last_log_cursor: "01JEX9K2M..."        # 消费位点 Offset，保障严格幂等

active_threads:                        # 球在自己手里的行动主线（超 stale_days 未触达自动退场）
  - id: "thr_xxx"
    status: active                     # active | blocked（与 pending_loops 严格正交）
    state: "..."
    next_action: "..."
    last_touched: 2026-12-07
    source_logs: ["01JEX..."]          # 强制证据锚点，防无根幻觉

pending_loops:                         # 球在外部的挂起闭环（不受 stale_days 误杀，到期催复核）
  - id: "loop_xxx"
    waiting_for: "..."
    check_after: "2026-12-10"
    source_logs: ["01JEX..."]

transient_constraints:                 # 短期精力/日程约束，必带 TTL
  - content: "..."
    expires_at: 2026-12-12             # 到期由确定性代码自动驱逐
    source_logs: ["01JEX..."]

open_questions:                        # 纯认知未决问题（超 stale_days 自动退场，解开后可入蒸馏队列）
  - id: "q_xxx"
    question: "..."
    last_touched: 2026-12-07
    source_logs: ["01JEX..."]
```

### 4.2 概率提取 × 确定性归约（Delta Ops + Deterministic Reducer）
1. **LLM Extractor**：输入 `当前 L1 + 增量微批 Log`，**只允许输出有限操作原语**：
   - `NOOP`（90% 无状态变化流水直接剪枝丢弃）
   - `UPSERT_THREAD(id, status, state, next_action, source_log_id)`
   - `CLOSE_THREAD(id, resolution, distill_worth: bool)`（闭环移出 L1；若 `distill_worth=true`，自动投递 `source_logs` 指针进 `distill_candidates` 衔接 L3 蒸馏）
   - `ADD_CONSTRAINT(content, expires_at, source_log_id)`
   - `TOUCH(id)`
2. **Deterministic Reducer（纯代码，零幻觉）**：
   - 校验所有 `source_log_id` 真实存在于本批 Log；
   - 按 `id` 执行字段级局部合并，物理杜绝更新 A 线程误删 B 线程；
   - 执行确定性 GC（驱逐过期约束；超过 $N$ 天未 `TOUCH` 的线程自动移出并向 Log 写一条 `auto_evicted` 审计事件）；
   - 原子推进 `last_log_cursor`。

### 4.3 流式触发时机与 KV-Cache 保护策略
| 触发源 | 触发条件 | 对活跃物理 Epoch 的处理 |
| :--- | :--- | :--- |
| **静默裂口** | 连续静默满 $\Delta t_{\text{idle}}$ | 后台异步投影更新 `L1`，回收旧 Epoch |
| **高水位线** | 活跃 Epoch 触及 Token/时长水位线 | 投影更新 `L1`，以 `新 L1 + 末尾 K 轮重叠尾消息` 无感切帧 |
| **外部异步事件** | 手机速记 / 外部变更 / Worker 结束（经短防抖） | 后台异步投影写盘；**若存在活跃 Epoch，绝不回改前缀（防击穿 KV-Cache），以极简 `[State Delta]` 追加到 Epoch 尾部** |
| **读时兜底** | 新开 Epoch 时检测到 `last_log_cursor` 略落后（≤ 5 条） | **不阻塞同步投影**，直接合并加载 `旧 L1 + 尾随生 Log`（Read-Your-Own-Writes），后台异步追平 |
| **慢轨全量校准** | 每周低谷定时任务或手动 `rebuild` | 取最近 7~14 天原始 `L2 Log` 全量重投影并与当前 `L1` 做 Diff，消除增量累积零偏与实体分裂重复 |

---

## 5. `L2 Log → L3 PersonalWiki` 离线睡眠蒸馏与信念更新

为防止流态分离引发“断流（Wiki 停更）”或“内部规则自相矛盾”，由后台离线蒸馏 Worker 周期性（按周/月/项目节点）运行：
1. 优先顺着 `distill_candidates` 指针回溯高价值原始 `Log` 证据链；
2. 提炼新认知：成熟规律生成 `10-Topics/` 增改草案，半成品火花投入 `20-Inbox/`；
3. **信念冲突检测（Belief Revision）**：主动比对近期真实实践与 `00-Me/` / `10-Topics/` 既有结论的逻辑矛盾，标红输出 Diff 提案；
4. **严格人工裁决门**：所有 L3 变更必须经用户审阅确认后才落盘并做 Git commit。
