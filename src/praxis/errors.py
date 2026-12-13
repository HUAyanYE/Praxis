"""Structured exception hierarchy for Praxis."""

from pathlib import Path


class PraxisError(Exception):
    """Base error for all Praxis operations."""


class ConfigError(PraxisError):
    """Raised when configuration is missing or invalid."""


class SensitiveDataBlockedError(PraxisError):
    """Raised when input matches a configured redaction/guard pattern."""

    def __init__(self, matched_pattern: str) -> None:
        self.matched_pattern = matched_pattern
        super().__init__(
            f"Input blocked by guard pattern: {matched_pattern!r}. Use --force to override."
        )


class CorruptedLogLineError(PraxisError):
    """Raised when a JSONL event file contains an unreadable or invalid line."""

    def __init__(self, file_path: Path, line_no: int, raw_excerpt: str, detail: str) -> None:
        self.file_path = file_path
        self.line_no = line_no
        self.raw_excerpt = raw_excerpt
        self.detail = detail
        super().__init__(
            f"Corrupted log line at {file_path}:{line_no} ({detail}): {raw_excerpt!r}"
        )


class PathTraversalError(PraxisError):
    """Raised when a read attempts to escape the allowed directory boundary."""

    def __init__(self, rel_path: str, detail: str = "path escapes allowed root") -> None:
        self.rel_path = rel_path
        super().__init__(f"Disallowed path {rel_path!r}: {detail}")


class LLMProjectionError(PraxisError):
    """Raised when LLM API call or structured JSON validation fails after retries."""


class ApprovalError(PraxisError):
    """Base error for Policy Gatekeeper and Approval Queue operations."""


class ApprovalNotFoundError(ApprovalError):
    """Raised when an approval ticket ID does not exist."""


class ApprovalExpiredError(ApprovalError):
    """Raised when attempting to execute an expired approval ticket."""


class ApprovalTamperedError(ApprovalError):
    """Raised when recomputed payload hash does not match ticket.payload_hash."""


class ApprovalStateError(ApprovalError):
    """Raised when an approval ticket is not in a valid state for the requested transition."""


class UnsupportedApprovalActionError(ApprovalError):
    """Raised when no executor is registered for an approval ticket's action_type."""


class WikiPatchError(PraxisError):
    """Base error for PersonalWiki patch compilation or execution."""


class AmbiguousPatchTargetError(WikiPatchError):
    """Raised when replace_block target_exact does not match uniquely (0 or >=2 hits)."""


class WikiConcurrentEditError(WikiPatchError):
    """Raised when PersonalWiki file changed on disk since patch compilation (base_sha256)."""


class SkillPatchError(PraxisError):
    """Base error for Skill/Role declarative patch compilation or execution."""


class SkillConcurrentEditError(SkillPatchError):
    """Raised when a skill or role file changed on disk since patch compilation."""


class SandboxError(PraxisError):
    """Base error for three-tier sandbox setup or execution."""


class SandboxUnavailableError(SandboxError):
    """Raised when a required sandbox runtime is unavailable (never silently degrades)."""


class HostScriptError(SandboxError):
    """Raised when a host_gated script is unregistered, has invalid args, or fails."""


class WorkerError(PraxisError):
    """Base error for Ephemeral Worker scheduling and execution."""


class WorkerConfigError(WorkerError):
    """Raised when a requested worker backend or repository configuration is invalid."""
