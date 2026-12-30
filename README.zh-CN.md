<div align="center">

# Praxis（实践闭环）

**极薄、本地主权可控的 Personal Agent 微内核平台：纯文本记忆与决策边界、确定性安全门禁、可插拔三类外设与零知识 E2EE 移动端中继。**

[English](README.md) | 简体中文

[![CI](https://github.com/HUAyanYE/Praxis/actions/workflows/ci.yml/badge.svg)](https://github.com/HUAyanYE/Praxis/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?style=flat-square)](pyproject.toml)
[![Rust 2021](https://img.shields.io/badge/rust-relay--rs-DEA584?style=flat-square)](relay-rs/Cargo.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-15803D?style=flat-square)](LICENSE)
[![Local-First](https://img.shields.io/badge/数据主权-Markdown%20%2B%20Git-1C1917?style=flat-square)](docs/02-memory-and-log.md)

</div>

---

## 1. 为什么做 Praxis？

当前 AI 工具生态存在三组结构性错配：

1. **记忆孤岛与主权丧失**：你在聊天软件、Coding CLI、笔记工具之间留下的上下文彼此割裂，且受制于厂商黑盒；换模型/换工具即归零，黑盒记忆也容易被 AI 自激回声室污染。
2. **强执行器“裸奔”与缺乏边界**：外部强执行工具默认带着宿主机全量权限与隐私数据运行，既不敢放心委派，又难以把执行过程与成果沉淀回长期个人记忆。
3. **被动响应式工具 vs 噪音式提醒**：现有工具要么不问就完全静止，要么全量转发外部消息制造噪音，缺少一个真正理解你长期原则与当前进度的中枢，在真实拐点给出**「有用 × 必要」**的行动决策建议。

**Praxis 的定位**：不重复造垂直执行器，也不往内核塞重型运行时或平台 SDK；只构建最薄、100% 本地可控的**个人控制平面微内核**，让你的长期记忆、工作习惯与决策边界凌驾于一切可替换的模型和工具之上。

---

## 2. 架构全景：轻量微内核 × 三类正交外设

```text
  [ Channel：双向交互控制端 ]   电脑 CLI/TUI · Android E2EE PWA（经云端零知识 Rust Relay）
                 │              本人主权对话、全双工打断转向、决策卡拍板、/focus 与 /handoff
                 ▼
  ┌───────────────────────────────────────────────────────────────────────────┐
  │                        Praxis 轻量微内核                                   │
  │  · 主权记忆面：L2 PersonalLog (WAL) → L1 活跃黑板 → L3 PersonalWiki        │
  │  · 主动决策面：跨源融合 + 「有用 × 必要」双漏斗 + 反馈校准自治边界           │
  │  · 安全门禁面：单调污点追踪 + HMAC 审批票据 + 可回查 JIT 能力租约           │
  │  · 模型平面  ：OpenAI-Compat / Anthropic / Gemini / Ollama 角色路由与池化  │
  └──────────────▲────────────────────────────────────────┬───────────────────┘
                 │ 单向 Signal（0-LLM 前置降噪）           │ 隔离派发 + Exit Hook 归流
  [ Source：单向信息收集源 ]                      [ Executor：可插拔执行器 ]
  本地 Git / 自定义命令 / 外部采集器               独立 Worktree / 外部 CLI / 只读调研
```

> **活体架构手册**：直接离线打开 [`docs/architecture-map.html`](docs/architecture-map.html)（或运行 `praxis map --open`），即可浏览经 AST 实时扫描生成的 SVG 架构拓扑、接口与 563+ 公开符号极速索引、四条核心运行生命线泳道，以及跨层依赖审计矩阵。

---

## 3. 核心能力一览

- **三层主权存储与零按钮自动沉淀（`L2 → L1 → L3`）**：
  - **L2（`PersonalLog/`）**：只追加不覆写的纯文本 JSONL/Markdown 流水账（WAL + ULID + 信任标签）；`.cache/index.sqlite`（SQLite FTS5）仅为可随时销毁重建的派生索引。
  - **L1（`active-state.yaml`）**：空闲 30 分钟或跨自然日自动结算并增量归约出的轻量活跃黑板，保证开机秒载、极低 Token 体积。
  - **L3（`PersonalWiki/`）**：主脑严格只读的长期认知真值与私域原则（`00-Me/`），仅经离线蒸馏生成补丁并由本人审批门放行后写入。
- **零端口常驻总机与全双工打断转向**：
  - 单实例后台 Daemon 通过带角色鉴权的 Windows 命名管道 / Unix Domain Socket（`AF_UNIX`）通信（零本地监听端口），支持生成中途即时抢占打断并保留半句现场，以及电脑 CLI 与手机端之间的 `/handoff` 无损接力。
- **零知识端到端加密手机端 PWA（`relay-rs/` + `pwa/`）**：
  - 单个约 5 MB 的 Rust 二进制同时托管 Android WebCrypto PWA 与纯密文 WebSocket 盲中继（P-256 ECDSA 配对 + 临时 ECDH/HKDF + AES-256-GCM），云端服务器全程看不到任何明文、diff 或密钥。
- **可插拔模型平面（Model Plane）**：
  - 原生适配 **OpenAI-Compat / Anthropic / Gemini / Ollama**，支持按角色独立路由（`chat` / `projector` / `distiller`）、Keep-Alive 长连接池、`extra_body` 透传、本地模型自动发现以及 DPAPI/ACL 密钥隔离。
- **隔离沙箱执行器与确定性安全门禁（Gatekeeper）**：
  - 所有写代码与外部 CLI 任务均在独立 `git worktree`（`praxis/<task_id>` 受管分支）与净化环境中运行，不泄露宿主密钥与 `00-Me/` 私域，审阅 `/diff` 后才安全合并。
  - 外部来源内容单调标记 `external_untrusted` 污点，高危动作、Wiki 写入与 Tier 2 技能进化一律过带 HMAC 防伪签名的审批门与可回查 JIT 临时租约。
- **可插拔信息源与「有用 × 必要」主动决策卡**：
  - 入口层 0-LLM 确定性前置降噪与幂等去重；仅在存在真实拐点、超出自治边界且有可执行选项时推送离散 `DecisionCard`，并根据用户采纳/驳回持续校准自治边界。

### 明确的非目标（Non-Goals）

- **不内置重型运行时与平台 SDK**：内核中绝不塞入 Docker、无头浏览器、本地向量库/模型权重或特定 IM/SaaS SDK，一律通过外设契约按需接入。
- **不做无差别噪音提醒器**：绝不把未经跨源拐点判断的原始邮件、通知或常规指标直接弹窗打扰用户。
- **不以黑盒数据库为唯一事实源**：所有个人长期资产必须随时可用普通编辑器与 Git 直接阅读、备份和迁移。

---

## 4. 快速上手（Quickstart）

### 环境要求

- **Python 3.12+**
- [`uv`](https://docs.astral.sh/uv/)（推荐）或 `pip`
- **Git**（用于 `PersonalWiki` / `PersonalLog` 版本管理及隔离 `worktree` 沙箱）
- *（可选）* **Rust stable**（用于编译自托管零知识手机中继 `relay-rs/`）

### 第一步：安装

```bash
git clone https://github.com/HUAyanYE/Praxis.git
cd Praxis

# 推荐使用 uv 安装
uv sync

# 或使用 pip
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

### 第二步：初始化本地主权工作区

```bash
uv run praxis init
```

该命令会生成 `~/.praxis/`（含 `config.toml`、`models.toml`、`.env` 模板）及纯文本 `PersonalLog/`、`PersonalWiki/` 目录骨架。

### 第三步：配置模型与密钥

```bash
# 自动发现本机 Ollama / LM Studio 模型
uv run praxis model discover

# 或添加云端模型档案，并用本地密钥库安全保存 API Key
uv run praxis model add
uv run praxis secret set <ENV_VAR_NAME>

# 查看与测试连通性
uv run praxis model list
uv run praxis model test
```

### 第四步：启动常驻总机并进入对话

```bash
# 启动后台零端口内核 Daemon
uv run praxis start

# 挂载交互终端（支持全双工流式输出与斜杠命令）
uv run praxis

# 查看系统、记忆、Worker 与决策卡态势
uv run praxis status
```

### 第五步：打开活体架构手册

```bash
uv run praxis map --open
```

---

## 5. 常用 CLI 命令速查

| 分类 | 核心命令 |
| :--- | :--- |
| **总机与交互终端** | `praxis start` · `praxis stop` · `praxis restart` · `praxis logs` · `praxis`（挂载对话）· `praxis --standalone` · `praxis status` |
| **记忆与知识库** | `praxis log` · `praxis search <关键词>` · `praxis project` · `praxis distill` · `praxis rebuild-l1` · `praxis index rebuild` |
| **审批门与治理** | `praxis approvals` · `praxis approve <id>` · `praxis reject <id>` · `praxis revise <id>` |
| **执行器与沙箱** | `praxis run` · `praxis attach` · `praxis web` · `praxis red-team` · `praxis worktree list\|diff\|followup\|merge\|clean` · `praxis backend list\|register\|verify` |
| **信息源与主动决策** | `praxis source list` · `praxis sync` · `praxis signals` · `praxis decisions` · `praxis decide` · `praxis boundary list\|focus\|unmute` |
| **模型与密钥库** | `praxis model list\|add\|use\|test\|discover\|remove` · `praxis secret set\|list\|delete` |
| **手机端 E2EE 中继** | `praxis device pair` · `praxis device list` · `praxis device revoke` · `praxis gateway run`（部署见 [`relay-rs/README.md`](relay-rs/README.md)） |
| **技能进化与活图谱** | `praxis skill list\|learn\|curate\|pin\|lock\|ledger\|rollback` · `praxis map --check --build --open` |

---

## 6. 手机端零知识 E2EE 部署

想在出门时用 Android Chrome 端到端加密直连家里的 Praxis 内核（支持打断转向、决策卡拍板、跨端 `/handoff`）：

1. 按 **[`relay-rs/README.md`](relay-rs/README.md)** 在 Linux VPS 上编译并部署单文件 Rust 中继（仓库已附带 `Caddyfile.example`、`nginx.conf.example` 与 `praxis-relay.service`）；
2. 在本机 `~/.praxis/config.toml` 配置 `[mobile]` 并在 `~/.praxis/.env` 设置 `PRAXIS_RELAY_HOST_TOKEN`；
3. 执行 `praxis device pair --name android`，在手机 Chrome 打开配对链接并点击「添加到主屏幕」。

---

## 7. 文档索引

| 文档 | 核心内容 |
| :--- | :--- |
| [docs/architecture-map.html](docs/architecture-map.html) | **活体架构手册**（纯离线 SVG 拓扑、接口与 563+ 符号极速索引、运行生命线、存储与跨层审计矩阵） |
| [docs/architecture-map.yaml](docs/architecture-map.yaml) | v2 架构声明清单：AST 符号锚点、拓扑契约边与分级边界守卫规则 |
| [docs/01-architecture.md](docs/01-architecture.md) | 架构总纲：五大核心定位、微内核 × 三类正交外设、「有用 × 必要」主动决策与三层治理 |
| [docs/02-memory-and-log.md](docs/02-memory-and-log.md) | 流式记忆与 Log 引擎：无会话连续流 × 隐式 Epoch 轮换、WAL/FTS5、L1 增量投影 |
| [docs/03-harness-and-workers.md](docs/03-harness-and-workers.md) | 执行器与 Harness 契约：Skill × 确定性脚本边界、双态 Ephemeral Worker 与诊断机制 |
| [docs/04-roadmap-and-tradeoffs.md](docs/04-roadmap-and-tradeoffs.md) | 工程落地方针：内核自建 vs 基建借壳、Python 3.12+ 轻量技术栈选型与权衡 |
| [docs/05-implementation-plan.md](docs/05-implementation-plan.md) | 工程施工图：本地三域物理布局、模块边界与阶段验收标准 |
| [docs/specs/](docs/specs/) | 分阶段详细规格书（`M1-M2`、`M3-M4`、`M5`、`M6`） |
| [relay-rs/README.md](relay-rs/README.md) | 零知识 E2EE Rust 中继 + 内嵌 Android PWA 编译与部署指南 |
| [SECURITY.md](SECURITY.md) | 威胁模型、密码学与沙箱安全边界及漏洞负责任披露渠道 |

---

## 8. 开发与质量门禁

```bash
uv run praxis map --check --build   # 校验架构零漂移与红线规则，并重新生成离线图谱
uv run ruff check src tests         # 代码风格检查
uv run pyright src tests            # Strict 静态类型检查
uv run pytest                       # 全量自动化测试（158+ 用例）
```

贡献规范与架构红线请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [AGENTS.md](AGENTS.md)。

## 许可证

本项目基于 [Apache License 2.0](LICENSE) 开源。
