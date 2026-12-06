# 05. 工程落地施工图（Implementation Blueprint）

> 本施工图严格承接 [01-architecture.md](01-architecture.md) ~ [04-roadmap-and-tradeoffs.md](04-roadmap-and-tradeoffs.md)，目标是以**最小代码量、零重型框架、每阶段可独立交付验收**的节奏，将 `Praxis` 从规格文档推进到可日常运行的工程系统。

---

## 1. 本地物理布局（三域物理隔离）

Praxis 严格区分「代码仓库」「主权资产」「微内核运行态」三个物理目录，任何运行态缓存随时可删可重建：

```text
E:\Wiki-Base\
├── PersonalWiki\                 # 【主权资产 L3】只读挂载给 Praxis；写变更只能走审批门 Diff + Git commit
└── PersonalLog\                  # 【主权资产 L2】事件事实源 WAL（独立 Git 仓，与 Wiki 物理隔离）
    ├── events\YYYY-MM.jsonl      # 唯一事实源：按月分片不可变语义事件流
    ├── journals\                 # 人类手写长随笔（Markdown）
    ├── transcripts\              # 冷档：逐字原始对话与底层 Trace
    └── .cache\index.sqlite       # 纯派生 FTS5 索引（进 .gitignore，随时 1 秒重建）

D:\LocalRepository\Praxis\        # 【项目代码仓】纯程序与测试，不含个人隐私数据
└── ...

~/.praxis/ (或独立本地状态根)      # 【运行态与个人配置】不进开源代码仓
├── config.toml                   # 路径绑定（wiki_dir / log_dir / model_providers / external_clis）
├── active-state.yaml             # 【L1】实时状态黑板（≤ 1.5k tokens，含 last_log_cursor）
├── distill-queue.json            # 待蒸馏候选指针队列（由 CLOSE_THREAD 投递）
├── approvals.json                # 主进程审批门待审票据队列（含 payload_hash / expires_at / tainted）
├── telemetry\runs.jsonl          # 独立执行度量表（仅计 active_sec，与 PersonalLog 隔离）
├── roles\                        # 1 对 N 专家角色配置（仅挂载于 Worker 独立顶部 System Prompt）
│   ├── code-auditor.md
│   ├── red-team.md
│   └── control-tutor.md
└── skills\                       # 按需加载的流程 Skill（含 workaround_for 元数据标签）
```

---

## 2. `Praxis` 源码目录规划（模块边界严格正交）

严格控制在极薄微内核体量内，全部强类型（`Python 3.12+` / `uv` / `Pydantic v2` / `pyright` strict / `ruff`）：

```text
D:\LocalRepository\Praxis\
├── pyproject.toml                # uv 管理；暴露统一 CLI 入口 `praxis`
├── src/praxis/
│   ├── __init__.py
│   ├── cli.py                    # Typer 命令行总入口（薄路由层，无子命令直进 chat.py）
│   ├── chat.py                   # 永久交互式连续流主入口（M2 只读版，M3/M4 增量挂载审批与 Worker）
│   ├── config.py                 # 配置加载与路径校验（Pydantic Settings）
│   ├── schemas/                  # 【唯一契约定义层：全纯 Pydantic v2，零 IO】
│   │   ├── log.py                # LogEvent (ULID / ts / kind / trust / payload，5 永久字段)
│   │   ├── state.py              # ActiveStateL1 (4 正交槽位 + TTL/时间收敛) & DeltaOp 联合类型
│   │   ├── worker.py             # WorkerInvocation / WorkerReturn / SandboxProfile / Budget
│   │   ├── approval.py           # ApprovalTicket (payload_hash / expires_at / tainted)
│   │   └── telemetry.py          # RunMetric (active_sec / cost_usd / est_tier / outcome)
│   ├── storage/                  # 【确定性存储与索引层，零 LLM】
│   │   ├── log_store.py          # JSONL Append-Only 写入、按 cursor 增量读取、按时间窗切片
│   │   ├── index_db.py           # SQLite + FTS5 派生索引构建与全量重建（rebuild_index）
│   │   ├── state_store.py        # active-state.yaml 原子读写与文件锁
│   │   └── wiki_reader.py        # PersonalWiki 只读两级寻址（AGENTS.md → _index.md → 笔记）
│   ├── llm/                      # 【极薄模型适配层，≤ 150 行，绝不引重框架】
│   │   └── client.py             # OpenAI 兼容 httpx.AsyncClient 原生异步薄封装（≤ 150 行）
│   ├── memory/                   # 【记忆代谢核心】
│   │   ├── reducer.py            # ★ 纯确定性 Reducer：证据校验、按 ID 合并、TTL GC、上限保护
│   │   ├── projector.py          # Log → L1 增量投影（LLM 提取 Delta Ops + Reducer）与全量重放
│   │   ├── context_packer.py     # 四路上下文最小装配（Role / 00-Me / L1+现场 / 按需 Topic）
│   │   └── distiller.py          # L2 → L3 离线睡眠蒸馏、冲突检测 Diff 生成与周度 Top-N 瓶颈报告
│   ├── gatekeeper/               # 【确定性安全与审批门，零 LLM】
│   │   ├── policy.py             # Policy Engine：(action, target, tainted) → ALLOW/DENY/REQUIRE_APPROVAL
│   │   ├── approvals.py          # 票据队列管理、SHA-256 哈希锁校验（防 TOCTOU）、过期清理
│   │   └── wiki_patcher.py       # 批准后执行 PersonalWiki 原子打补丁 + Git commit + 审计写入
│   ├── workers/                  # 【统一 Ephemeral Worker 调度器】
│   │   ├── runner.py             # 统一派发（detached / interactive_attached）、Exit Hook 归流、双线熔断
│   │   ├── sandbox.py            # 四级隔离实现：tool_readonly / worktree_native / container_isolated / host_gated
│   │   ├── inhouse.py            # 轻量内置只读子 Agent 循环（深检索 / 红军审稿 / 蒸馏）
│   │   └── external_cli.py       # 外部专业 CLI 适配器（前台直连继承 stdio，后台无头捕获输出）
│   ├── eval/                     # 【个人回归评测引擎】
│   │   ├── runner.py             # 读取 evals/cases/*.yaml，串联 Tier 1/2 判卷与消融对比
│   │   └── pairwise_judge.py     # 匿名打乱 A/B + Good/Bad 锚点成对盲测
│   └── daemon/                   # 【仅在阶段 2（M5）按需启用，M1~M4 不写】
│       └── loop.py               # asyncio 无会话连续流主循环、静默/水位 Epoch 轮换与尾追加 Delta
├── evals/
│   ├── cases/                    # 个人 Golden 回归用例（源自真实打回记录）
│   └── fixtures/                 # 冻结的输入快照与 Good/Bad 锚点文本
└── tests/                        # pytest 单元测试（同时承载 Tier 1 确定性 Eval）
```

---

## 3. 分阶段施工里程碑与依赖拓扑

```mermaid
flowchart LR
    M1["M1: 数据契约 + PersonalLog + FTS5 索引\n(纯确定性，零 LLM)"]
    M2["M2: Log→L1 投影算子 + 确定性 Reducer\n(最小 LLM + Tier 1 回归护城河)"]
    M3["M3: 确定性审批门 + 上下文装配 + 离线蒸馏\n(打通 L2→L3 安全闭环)"]
    M4["M4: 双态 Worker + 四级沙箱 + 双线熔断\n(接通外部专业 CLI 与 Exit Hook 归流)"]
    M5["M5: Personal Eval 消融引擎 + 阶段 2 微内核\n(痛点验证后再抽离常驻守护进程)"]

    M1 --> M2 --> M3 --> M4 --> M5
```

---

### Milestone 1：数据契约基座 + `PersonalLog` 流水引擎 + 只读 `WikiReader`（纯确定性，0 LLM）

**目标**：把个人事件事实源（WAL）、强类型 Schema 与 `PersonalWiki` 只读白名单层彻底焊死，当天即可零摩擦记流水。

**施工清单**：
1. 用 `uv init` 初始化 `pyproject.toml`，锁定 `pydantic`, `pyyaml`, `typer`, `rich`, `python-ulid`, `httpx`, `ruff`, `pyright`, `pytest`；
2. 实现 `schemas/` 全部 5 份 Pydantic v2 模型（含不可变字段校验、信任枚举 `owner | derived | external_untrusted`）；
3. 初始化独立目录 `E:\Wiki-Base\PersonalLog`（含 `.gitignore` 忽略 `.cache/` 并 `git init`）；
4. 实现 `storage/log_store.py`、`storage/index_db.py` 与 `storage/wiki_reader.py`（前移交付 Tier 0 `tool_readonly` 路径白名单封装），暴露首批 CLI 命令：
   - `praxis log "随手记内容"`（零手工分类标签，自动生成 ULID、打包 5 字段 `trust: owner` 信封并 O(1) 追加至 `events/YYYY-MM.jsonl`）；
   - `praxis index rebuild`（从全部 `events/*.jsonl` 1 秒重建 `.cache/index.sqlite` FTS5 索引）；
   - `praxis search "关键词" --days 30`（按时间衰减权重排序返回匹配流水）。

**验收标准（DoD）**：
- `pyright` 与 `ruff` 零警告；
- `pytest` 覆盖：跨月分片追加、ULID 单调有序、删掉 `.cache/index.sqlite` 后全量重建 100% 一致、按 `cursor` 断点增量读取幂等、`wiki_reader` 路径穿越拦截。

---

### Milestone 2：`Log → L1` 投影算子 + `praxis` 只读交互主入口（提前进入日常可用态！）

**目标**：跑通无漂移的 `L1` 实时状态黑板，并提前交付无参数 `praxis` 交互式连续流入口（读通 `00-Me + PersonalWiki + PersonalLog + L1`，退出自动结算更新 `L1`），原生采用 `async/await` 零后期翻修债。

**施工清单**：
1. 实现 `llm/client.py`（≤ 150 行薄 `httpx.AsyncClient` 原生异步客户端，支持 `complete_json` 与 `chat_turn` 工具调用）；
2. 实现 `memory/reducer.py`（纯函数、无 IO、100% 单测覆盖）：
   - 校验每条 `DeltaOp` 引用的 `source_log_id` 必在输入微批内；
   - 按 `id` 字段级局部合并（绝不误删未提及线程）；
   - 执行确定性 TTL 驱逐（清理过期 `transient_constraints`；超 14 天未 `TOUCH` 的线程与问题移出并生成 `system_audit` 事件）；
   - 非阻断 `warn_char_budget` 体积告警与 `pending_loops` 到期 `check_after` 复核提醒（不设僵化条数硬拒收）；
   - 捕获 `CLOSE_THREAD(distill_worth=True)` 投递至 `distill-queue.json`；
   - 原子推进 `last_log_cursor`；
3. 实现 `memory/context_packer.py` 主干（前移拼装主 Epoch 稳定前缀 + `L1` 超预算热度折叠视图 + 尾随未投影 Log 合并）；
4. 实现原生异步 `memory/projector.py` 与交互主循环 `chat.py`，暴露命令：
   - `praxis`（无子命令）：进入永久主交互连续流（挂 `read_wiki` 与 `search_log` 只读工具，支持 `/status` `/flush` `/exit`，退出或切帧自动存 transcript、写 `epoch_digest` 并更新 `L1`）；
   - `praxis project` / `praxis rebuild-l1 --days 14` / `praxis status`。

**验收标准（DoD）**：
- 通过 [M1-M2-spec.md](specs/M1-M2-spec.md) 全部 20 项离线自动化测试，敲 `praxis` 可直接与只读版幕僚长连续对话并完成自动结算闭环。

---

### Milestone 3：主进程确定性审批门 + `L2 → L3` 离线蒸馏（安全写入闭环）

**目标**：为已可用的只读版 `praxis` 补齐受控写入能力，打通从日常 `PersonalLog` 到 `PersonalWiki` 的安全闭环。

**施工清单**：
1. 实现 `gatekeeper/policy.py` 与 `gatekeeper/approvals.py`：
   - 策略引擎实现 `(action_type, target_resource, tainted)` 三态判定；
   - 票据持久化至 `approvals.json`，强制计算并落盘 `payload_hash`（SHA-256）、`expires_at` 与 `tainted` 标记；
   - 实现 CLI 与主交互流内批复：`praxis approvals list`、`praxis approve <id>`（复核未过期 + 哈希一致后由确定性代码执行 + 记 `system_audit`）、`praxis reject <id> --reason "..."`（记入 `PersonalLog` 作负样本）；
2. 实现 `gatekeeper/wiki_patcher.py`：封装 `PersonalWiki` 唯一受控写入通道（只接受通过审批门的 unified diff，打补丁后自动执行 `git commit`）；
3. 扩展 `memory/context_packer.py` 支持蒸馏与 Worker 场景的最小上下文装配；
4. 实现原生异步 `memory/distiller.py` 与 `praxis distill --days 7`：
   - 优先沿 `distill-queue.json` 回溯原始 `Log` 证据链；
   - 结合 `PersonalWiki` 既有笔记做新知识提炼与信念冲突检测；
   - **绝不直接改文件**，全部打包成 Diff 票据送入 `approvals.json` 等待人工裁决。

**验收标准（DoD）**：
- 安全红线测试通过：篡改 `approvals.json` 载荷后 `praxis approve` 因 `payload_hash` 不匹配硬拒绝；过期票据硬拒绝；上下文带 `external_untrusted` 时 `tainted=True` 强制拦截写操作；
- 端到端实测：从 `praxis log` → `praxis project` → `praxis distill` → `praxis approve` 成功在 `PersonalWiki` 产出一个干净 Git commit。

---

### Milestone 4：统一双态 `Ephemeral Worker` + 四级沙箱 + 极简双线熔断

**目标**：接通外部专业 Coding/Research CLI 与内置只读子进程，实现前台直连零传话损耗、后台托管不烧账单、结束强制 Squash Merge 归流。

**施工清单**：
1. 实现 `workers/sandbox.py` 四档物理隔离：
   - `tool_readonly`：仅注册受路径白名单限制的只读工具集合（无 Shell）；
   - `worktree_native`：自动 `git worktree add` 独立分支 + 剔除敏感环境变量 + 调用外部 CLI 原生沙箱；
   - `container_isolated`：无特权 Docker/WSL2 容器单 worktree 挂载 + 默认 `--network=none`（专跑陌生代码）；
   - `host_gated`：仅允许执行预注册脚本白名单，高危写操作强制经 `gatekeeper` 审批；
2. 实现 `workers/inhouse.py`（轻量内置只读子 Agent，支持红军审稿与本地深检索）与 `workers/external_cli.py`（适配器模式接入 1~2 个主力外部 Coding CLI）；
3. 实现 `workers/runner.py`：
   - 支持 `praxis run --mode detached`（后台异步）与 `praxis attach`（前台直连，直接继承宿主机终端 stdio，绝不自搓跨平台 PTY）；
   - 实现极简双线熔断：`S/M/L` 三档经验 `soft_pause`（挂起求援 + `praxis extend` 突破，挂起期间暂停 `active_sec` 计时）、可覆盖 `hard_ceiling_usd`、确定性零进展死循环检测；
   - 实现强制 **Exit Hook**：任务结束/Detach 时自动生成语义摘录（保持 `owner` vs `derived/external_untrusted` 信任分离）归流进 `PersonalLog`，并向 `telemetry/runs.jsonl` 写一行度量记录；
4. 在 `praxis distill` 周报末尾挂接 20 行离线 Top-N 异常慢/高耗任务诊断脚本。

**验收标准（DoD）**：
- 在一个真实开源/练习仓库实测 `worktree_native` + `interactive_attached`：直连对话零卡顿、主分支零污染、退出后 `PersonalLog` 自动多出归流记录、`telemetry/runs.jsonl` 准确记录 `active_sec`（不含审批等待时间）。

---

### Milestone 5：Personal Golden Eval 引擎 + 按需演进微内核守护进程（阶段 2）

**目标**：建立防退化的个人回归护城河；**仅在 M1~M4 实际运行 ≥ 1 个月且真实痛点明确时**，再抽离常驻流式微内核。

**施工清单**：
1. 实现 `eval/runner.py` 与 `eval/pairwise_judge.py`，暴露 `praxis eval` 与 `praxis eval --ablate <rule_tag>`：
   - 跑通 Tier 1（`pytest` 硬断言）+ Tier 2（匿名 A/B + Good/Bad 锚点成对盲测）；
   - 支持按 `workaround_for` 标签一键筛查并消融旧模型过程补丁；
2. （阶段 2 按需启动）实现 `daemon/loop.py`：
   - 基于标准库 `asyncio` 的轻量本地常驻进程；
   - 落地无会话连续流 + 唯一活跃 Epoch 的静默裂口 / 高水位轮换 + 异步 `[State Delta]` 尾追加。

**验收标准（DoD）**：
- 将今晚的真实打回记录沉淀为仓库第一批 3~5 条 Golden 用例并成功跑通 `praxis eval`；
- 在换代测试中验证删减一条冗余过程规则后，Tier 1 零回归、Tier 2 胜率清晰可量化。

---

## 4. Windows 本地开发与合规避坑备忘（开工前必看）

1. **绝不在 Windows 上手搓通用 PTY 模拟层**：`interactive_attached` 前台直连外部 CLI 时，直接以 `subprocess` 继承当前终端 `stdin/stdout/stderr`，结束回收退出码与工作区 `git diff` / transcript，省掉 90% 的跨平台终端兼容性暗坑；
2. **文件原子写入与锁**：Windows 下同时有 Obsidian、定时脚本和 CLI 读写 `active-state.yaml` / `approvals.json` 时，所有状态写盘必须采用「写临时文件 → `os.replace()` 原子替换」，防止写半截文件损坏；
3. **JSONL 编码统一 UTF-8 无 BOM + LF 换行**：在 `log_store.py` 显式写死 `encoding="utf-8", newline="\n"`，防止 Windows 默认 GBK/CRLF 破坏跨平台同步与 Git diff；
4. **工作机与个人资产数据合规红线**：若在工作环境记录日常技术收获，严禁任何真实业务数据、客户信息、内部表结构或公司源码片段进入 `PersonalLog` / `PersonalWiki` 及公网同步通道——可在 `praxis log` 写入前置一条极轻的本地确定性脱敏/关键词拦截钩子。
