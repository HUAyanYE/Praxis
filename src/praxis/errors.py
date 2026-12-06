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
