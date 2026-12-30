<div align="center">

# Praxis

**A thin, local-first Personal Agent micro-kernel with sovereign plain-text memory, deterministic security boundaries, pluggable peripherals, and zero-knowledge E2EE mobile relay.**

English | [简体中文](README.zh-CN.md)

[![CI](https://github.com/HUAyanYE/Praxis/actions/workflows/ci.yml/badge.svg)](https://github.com/HUAyanYE/Praxis/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?style=flat-square)](pyproject.toml)
[![Rust 2021](https://img.shields.io/badge/rust-relay--rs-DEA584?style=flat-square)](relay-rs/Cargo.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-15803D?style=flat-square)](LICENSE)
[![Local-First](https://img.shields.io/badge/sovereignty-Markdown%20%2B%20Git-1C1917?style=flat-square)](docs/02-memory-and-log.md)

</div>

---

## Why Praxis?

Most AI agent setups break down along three structural fault lines:

1. **Fragmented Memory & Vendor Lock-In**: Context scattered across chat apps, coding CLIs, and note tools resets whenever you switch models or tools—and opaque agent memory quickly degrades into self-reinforcing echo chambers.
2. **Unsandboxed Execution**: Giving powerful coding or research agents unrestricted access to your host machine and private notes makes delegation unsafe, while keeping them isolated breaks memory continuity.
3. **Passive Tools vs. Noisy Alerts**: Existing assistants either sit silent until prompted or spam raw notifications. Few combine long-term personal principles, live work state, and external signals to intervene only when an action is both **necessary** and **useful**.

**Praxis** does not rebuild vertical coding agents or embed heavy runtimes. It builds the thinnest possible **100% locally owned personal control plane** so your memory, habits, and decision boundaries outlive any model or tool.

---

## Architecture at a Glance

Praxis separates a lightweight kernel from **three orthogonal peripheral interfaces** (`Channel`, `Source`, `Executor`):

```text
  [ Channel: Bidirectional Control ]   Desktop CLI/TUI · Android E2EE PWA (via Rust Relay)
                 │                     Owner chat, full-duplex barge-in, /focus & /handoff
                 ▼
  ┌───────────────────────────────────────────────────────────────────────────┐
  │                        Praxis Thin Micro-Kernel                           │
  │  · Sovereign Memory : L2 PersonalLog (WAL) → L1 Blackboard → L3 Wiki      │
  │  · Proactive Loop   : Cross-source fusion + "Useful × Necessary" funnel   │
  │  · Gatekeeper       : Monotonic taint tracking + HMAC approvals + JIT     │
  │  · Model Plane      : OpenAI-Compat / Anthropic / Gemini / Ollama router  │
  └──────────────▲────────────────────────────────────────┬───────────────────┘
                 │ Unidirectional Signals (0-LLM pre-filter) │ Isolated dispatch + Exit Hook
  [ Source: Read-Only Sensors ]                  [ Executor: Pluggable Workers ]
  Local Git / Commands / Watchers                Isolated Git worktrees / Coding CLIs / Web
```

> **Interactive Living Architecture Manual**: Open [`docs/architecture-map.html`](docs/architecture-map.html) offline (or run `praxis map --open`) to inspect the live AST-verified SVG topology, instant symbol/interface locator (563+ symbols across 95 tracked files), runtime lifelines, and cross-layer dependency audit matrix.

---

## Core Capabilities

- **Sovereign Three-Tier Memory (`L2 → L1 → L3`)**:
  - **L2 (`PersonalLog/`)**: Append-only Markdown/JSONL Write-Ahead Log (WAL) with ULIDs and source trust tags; SQLite FTS5 (`.cache/index.sqlite`) is strictly a rebuildable derived cache.
  - **L1 (`active-state.yaml`)**: Lightweight working blackboard automatically flushed on 30-minute idle or day rollover for instant cold-start context.
  - **L3 (`PersonalWiki/`)**: Read-only long-term knowledge and personal principles (`00-Me/`), updated only via distilled patches approved through `Gatekeeper`.
- **Zero-Port C/S Daemon & Full-Duplex Barge-In**:
  - Single-instance background daemon communicating over role-authenticated Windows Named Pipes / Unix domain sockets (`AF_UNIX`), supporting mid-stream cancellation/redirection and seamless `/handoff` between desktop CLI and mobile PWA.
- **Zero-Knowledge E2EE Mobile PWA (`relay-rs/` + `pwa/`)**:
  - Single ~5 MB Rust binary serving an installable Android WebCrypto PWA and a stateless ciphertext-only WebSocket relay (P-256 ECDSA pairing + ephemeral ECDH/HKDF + AES-256-GCM). The server never sees plaintext, diffs, or API keys.
- **Pluggable Model Plane**:
  - Native adapters for **OpenAI-Compatible**, **Anthropic**, **Gemini**, and **Ollama** with per-role routing (`chat`, `projector`, `distiller`), Keep-Alive pooling, `extra_body` pass-through, local model auto-discovery, and DPAPI/ACL secret isolation.
- **Isolated Workers & Deterministic `Gatekeeper`**:
  - Write-capable tasks run inside isolated `git worktree` sandboxes (`praxis/<task_id>` branches) with stripped environments and zero `00-Me/` private context leakage.
  - Monotonic `external_untrusted` taint tracking, HMAC-signed approval tickets, verifiable Just-in-Time (JIT) capability leases, and 3-tier skill evolution governance.
- **Proactive Signals & "Useful × Necessary" Decision Cards**:
  - Pluggable read-only `Source` pipeline with 0-LLM deterministic noise filtering; surfaces discrete, actionable `DecisionCard`s only at real inflection points and calibrates your autonomy boundary from feedback.

### Explicit Non-Goals

- **No heavy runtimes in the kernel**: No Docker, headless browsers, embedded vector DBs, local model weights, or SaaS SDKs inside core.
- **No noisy notification forwarding**: Raw emails, pings, or routine metrics never interrupt you without cross-source inflection judgment.
- **No black-box primary storage**: Every durable fact remains plain text under Git.

---

## Quickstart

### Prerequisites

- **Python 3.12+**
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`
- **Git** (for `PersonalWiki` / `PersonalLog` and isolated `worktree` workers)
- *(Optional)* **Rust stable** to build the self-hosted zero-knowledge mobile relay (`relay-rs/`)

### 1. Install

```bash
git clone https://github.com/HUAyanYE/Praxis.git
cd Praxis

# Recommended (with uv)
uv sync

# Or with pip
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Initialize Your Local Sovereign Workspace

```bash
uv run praxis init
```

This scaffolds `~/.praxis/` (`config.toml`, `models.toml`, `.env` template) along with your plain-text `PersonalLog/` and `PersonalWiki/` directories.

### 3. Configure Models & Secrets

```bash
# Discover local Ollama / LM Studio models automatically
uv run praxis model discover

# Or add a cloud model profile and store its API key securely
uv run praxis model add
uv run praxis secret set <ENV_VAR_NAME>

# Verify connectivity
uv run praxis model list
uv run praxis model test
```

### 4. Start the Daemon & Chat

```bash
# Start the background zero-port kernel daemon
uv run praxis start

# Attach the interactive console (full-duplex streaming & slash commands)
uv run praxis

# Check system, memory, worker, and decision status
uv run praxis status
```

### 5. Open the Living Architecture Manual

```bash
uv run praxis map --open
```

---

## Essential CLI Reference

| Category | Commands |
| :--- | :--- |
| **Lifecycle & Console** | `praxis start` · `praxis stop` · `praxis restart` · `praxis logs` · `praxis` (attach) · `praxis --standalone` · `praxis status` |
| **Memory & Knowledge** | `praxis log` · `praxis search <q>` · `praxis project` · `praxis distill` · `praxis rebuild-l1` · `praxis index rebuild` |
| **Approvals & Governance** | `praxis approvals` · `praxis approve <id>` · `praxis reject <id>` · `praxis revise <id>` |
| **Workers & Worktrees** | `praxis run` · `praxis attach` · `praxis web` · `praxis red-team` · `praxis worktree list\|diff\|followup\|merge\|clean` · `praxis backend list\|register\|verify` |
| **Sources & Decisions** | `praxis source list` · `praxis sync` · `praxis signals` · `praxis decisions` · `praxis decide` · `praxis boundary list\|focus\|unmute` |
| **Models & Secrets** | `praxis model list\|add\|use\|test\|discover\|remove` · `praxis secret set\|list\|delete` |
| **Mobile E2EE Relay** | `praxis device pair` · `praxis device list` · `praxis device revoke` · `praxis gateway run` (see [`relay-rs/README.md`](relay-rs/README.md)) |
| **Skills & Architecture Map** | `praxis skill list\|learn\|curate\|pin\|lock\|ledger\|rollback` · `praxis map --check --build --open` |

---

## Mobile E2EE PWA Deployment

To access your desktop Praxis kernel securely from Android Chrome (with full-duplex barge-in, decision cards, and `/handoff` worker relay):

1. Build and deploy the ~5 MB single-binary Rust relay on a Linux VPS following **[`relay-rs/README.md`](relay-rs/README.md)** (includes `Caddyfile.example`, `nginx.conf.example`, and `praxis-relay.service`).
2. Configure `[mobile]` in `~/.praxis/config.toml` and store `PRAXIS_RELAY_HOST_TOKEN`.
3. Run `praxis device pair --name android` and open the pairing link in Android Chrome -> **Add to Home screen**.

---

## Documentation Index

| Document | Scope |
| :--- | :--- |
| [docs/architecture-map.html](docs/architecture-map.html) | **Living Architecture Manual** (offline interactive SVG topology, interface/symbol locator, lifelines, storage & cross-layer audit) |
| [docs/architecture-map.yaml](docs/architecture-map.yaml) | Declarative v2 architecture manifest, AST symbol anchors & boundary rules |
| [docs/01-architecture.md](docs/01-architecture.md) | Master architecture: micro-kernel × orthogonal peripherals, proactive decision funnel, 3-tier governance |
| [docs/02-memory-and-log.md](docs/02-memory-and-log.md) | Continuous-stream memory, implicit Epoch rollover, WAL/FTS5, L1 incremental projection |
| [docs/03-harness-and-workers.md](docs/03-harness-and-workers.md) | Worker harness contracts, skills vs. deterministic scripts, dual-mode ephemeral workers |
| [docs/04-roadmap-and-tradeoffs.md](docs/04-roadmap-and-tradeoffs.md) | Engineering tradeoffs, build-vs-borrow philosophy, lightweight Python 3.12+ stack |
| [docs/05-implementation-plan.md](docs/05-implementation-plan.md) | Physical 3-domain layout, module boundaries, milestone acceptance criteria |
| [docs/specs/](docs/specs/) | Detailed milestone specifications (`M1-M2`, `M3-M4`, `M5`, `M6`) |
| [relay-rs/README.md](relay-rs/README.md) | Zero-knowledge E2EE Rust relay + embedded PWA build & VPS deployment guide |
| [SECURITY.md](SECURITY.md) | Threat model, cryptographic & sandbox guarantees, vulnerability disclosure |

---

## Development & Quality Gates

```bash
uv run praxis map --check --build   # Verify zero architecture drift & rebuild offline map
uv run ruff check src tests         # Lint
uv run pyright src tests            # Strict static type checking
uv run pytest                       # Full test suite (158+ tests)
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines and architectural invariants.

## License

Licensed under the [Apache License 2.0](LICENSE).
