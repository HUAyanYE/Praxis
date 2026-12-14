"""Isolated API key resolver (os.environ -> ~/.praxis/.env without mutating process env)."""

from __future__ import annotations

import os
import stat
from pathlib import Path

from praxis.errors import ConfigError

_MAX_DOTENV_BYTES = 262_144


def _parse_dotenv_value(raw_val: str) -> str:
    clean_val = raw_val.strip()
    if not clean_val:
        return ""
    if clean_val[0] in ("'", '"'):
        quote = clean_val[0]
        end_idx = 1
        out_chars: list[str] = []
        while end_idx < len(clean_val):
            ch = clean_val[end_idx]
            if quote == '"' and ch == "\\" and end_idx + 1 < len(clean_val):
                nxt = clean_val[end_idx + 1]
                if nxt in ('"', "\\"):
                    out_chars.append(nxt)
                    end_idx += 2
                    continue
            if ch == quote:
                return "".join(out_chars)
            out_chars.append(ch)
            end_idx += 1
        return "".join(out_chars)
    if " #" in clean_val:
        clean_val = clean_val.split(" #", 1)[0].strip()
    elif "\t#" in clean_val:
        clean_val = clean_val.split("\t#", 1)[0].strip()
    return clean_val


def parse_dotenv_text(raw: str) -> dict[str, str]:
    """Parse minimal KEY=VALUE .env text safely without executing shell syntax."""
    parsed: dict[str, str] = {}
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[7:].strip()
        if "=" not in stripped:
            continue
        key, val = stripped.split("=", 1)
        clean_key = key.strip()
        if not clean_key:
            continue
        clean_val = _parse_dotenv_value(val)
        if clean_val:
            parsed[clean_key] = clean_val
    return parsed


class SecretResolver:
    """Resolve model API keys from os.environ first, then ~/.praxis/.env (never mutates env)."""

    def __init__(self, env_file: Path | None = None) -> None:
        self.env_file = env_file

    def _load_dotenv(self) -> dict[str, str]:
        if self.env_file is None:
            return {}
        try:
            st = os.lstat(self.env_file)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                return {}
            if st.st_size > _MAX_DOTENV_BYTES:
                return {}
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
            fd = os.open(str(self.env_file), flags)
            try:
                fstat = os.fstat(fd)
                if not stat.S_ISREG(fstat.st_mode) or fstat.st_size > _MAX_DOTENV_BYTES:
                    return {}
                raw_bytes = os.read(fd, _MAX_DOTENV_BYTES + 1)
                if len(raw_bytes) > _MAX_DOTENV_BYTES:
                    return {}
            finally:
                os.close(fd)
            raw = raw_bytes.decode("utf-8-sig")
        except (OSError, UnicodeDecodeError):
            return {}
        return parse_dotenv_text(raw)

    def get_optional(self, env_name: str | None) -> str | None:
        if not env_name:
            return None
        from_os = os.environ.get(env_name, "").strip()
        if from_os:
            return from_os
        from_file = self._load_dotenv().get(env_name, "").strip()
        return from_file or None

    def resolve_required(self, env_name: str | None) -> str | None:
        """Return API key if `env_name` is configured, None if key not required, else raise."""
        if not env_name:
            return None
        val = self.get_optional(env_name)
        if not val:
            hint = f" (checked os.environ and {self.env_file})" if self.env_file else ""
            raise ConfigError(
                f"API key environment variable {env_name!r} is not set or empty{hint}."
            )
        return val
