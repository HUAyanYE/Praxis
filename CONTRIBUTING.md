# Contributing to Praxis

Thank you for your interest in contributing to **Praxis**!

## Architectural Non-Negotiables

Before opening a pull request, please review [AGENTS.md](AGENTS.md) and [docs/01-architecture.md](docs/01-architecture.md). All contributions must preserve these core invariants:

1. **Plain-Text + Git Sovereignty**: `PersonalWiki` (L3) and `PersonalLog` (L2 WAL) are plain text + Git. Databases (e.g. SQLite FTS5 in `.cache/`) are strictly rebuildable derived caches.
2. **Thin Micro-Kernel**: Never embed heavy runtimes (Docker, headless browsers, local vector DBs/model weights, or SaaS SDKs) inside the kernel. Integrate them via the orthogonal `Channel`, `Source`, or `Executor` contracts.
3. **Deterministic Safety**: Irreversible side effects, taint checks, and sandbox isolation must be enforced in deterministic code—never prompt-only guardrails.
4. **Zero Architecture Drift**: Every tracked file under `src/praxis/`, `relay-rs/src/`, and `pwa/` must belong to exactly one organ in `docs/architecture-map.yaml`, respect all `forbidden` boundary rules, and keep `docs/architecture-map.html` byte-for-byte synced.

## Development Setup

Requirements: **Python 3.12+**, [`uv`](https://docs.astral.sh/uv/) (recommended), and optionally **Rust (stable)** if modifying `relay-rs/`.

```bash
# Clone and install with dev dependencies
uv sync

# Or with pip in a virtual environment
pip install -e ".[dev]"
```

## Mandatory Pre-PR Verification

Every pull request must pass all four checks with zero errors:

```bash
# 1. Regenerate & verify the living architecture manual (zero drift + boundary rules)
uv run praxis map --check --build

# 2. Lint (Ruff)
uv run ruff check src tests

# 3. Strict static type checking (Pyright)
uv run pyright src tests

# 4. Full test suite
uv run pytest
```

If you modified `relay-rs/`:

```bash
cargo check --manifest-path relay-rs/Cargo.toml
cargo test --manifest-path relay-rs/Cargo.toml
```

## Keeping the Living Architecture Map in Sync

Whenever you add, move, or rename a module or public interface anchor:

1. Update [docs/architecture-map.yaml](docs/architecture-map.yaml) (`owned_globs`, `module_groups`, `interfaces`, or `boundary_rules`).
2. Run `uv run praxis map --check --build` to regenerate [docs/architecture-map.html](docs/architecture-map.html).
3. Verify `uv run pytest tests/test_archmap.py` passes (enforces zero drift, zero external URLs/CDNs, and byte-exact HTML sync).
