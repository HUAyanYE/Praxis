# Security Policy

Security and data sovereignty are foundational design invariants of **Praxis**—not optional add-ons.

## Security Model Overview

Praxis enforces deterministic, code-level boundaries rather than relying on prompt instructions:

1. **Monotonic Taint Tracking & Trust Tiers**:
   - Interactive owner input (`Channel`) is labeled `owner`; local sensors are `derived`; external content (web, third-party messages, external workers) is labeled `external_untrusted`.
   - Once `external_untrusted` enters a flow, `tainted = true` propagates monotonically and blocks unapproved high-impact actions.
2. **HMAC-Signed Approvals & JIT Capability Leases**:
   - Sensitive mutations (`PersonalWiki` patches, Tier 2 skill promotions, host scripts, privilege escalations) require explicit owner approval backed by keyed HMAC verification (`src/praxis/gatekeeper/`).
   - Short-lived Just-in-Time (JIT) leases are verified at consumption time against signed approval tickets.
3. **Isolated Worker Sandboxes**:
   - Coding and research tasks execute inside isolated `git worktree` sandboxes (`praxis/<task_id>` branches) with sanitized environments (API keys stripped; private `00-Me/` context never injected into external workers).
   - Destructive worktree cleanup is restricted to managed `praxis/` branches.
4. **Local Secret Vault & Zero-Port IPC**:
   - Model API keys and runtime tokens are stored in `~/.praxis/secrets.dpapi.json` (Windows DPAPI + NTFS ACL hardening) or isolated `.env` files, never passed into worker child environments.
   - The local daemon communicates over role-authenticated Windows Named Pipes / Unix domain sockets (`AF_UNIX`) rather than exposing open localhost TCP ports.
5. **Zero-Knowledge E2EE Mobile Relay (`relay-rs`)**:
   - Mobile PWA communication uses P-256 ECDSA pairing, ephemeral ECDH + HKDF session key derivation, and AES-256-GCM frame encryption.
   - The cloud Rust relay only forwards opaque ciphertext and fails closed unless `RELAY_HOST_TOKEN` is configured.

## Reporting a Vulnerability

If you discover a security vulnerability in Praxis, `relay-rs`, or the PWA client:

- **Do not open a public GitHub issue** with exploit details.
- Use **GitHub Private Vulnerability Reporting** (Security tab -> *Report a vulnerability*) on this repository.
- Please include:
  - A clear description of the vulnerability and affected files/components;
  - Steps to reproduce or a minimal proof-of-concept;
  - Expected security invariant vs. observed behavior.

We aim to acknowledge reports within **72 hours** and coordinate a fix before public disclosure.

## Scope Notes

- **In Scope**: Bypassing `Gatekeeper` approval/taint checks, worktree path traversal or branch-protection bypasses, IPC role spoofing, DPAPI/ACL secret leakage into worker environments, E2EE cryptographic or replay flaws in `src/praxis/mobile/` / `pwa/` / `relay-rs/`.
- **Out of Scope**: Vulnerabilities requiring pre-existing full administrative/root compromise of the user's local host machine, or third-party LLM provider server-side incidents.
