"""Isolated API key resolver (os.environ -> Windows DPAPI vault -> ~/.praxis/.env)."""

from __future__ import annotations

import base64
import json
import os
import stat
from pathlib import Path
from typing import cast

from praxis.errors import ConfigError
from praxis.storage.atomic import atomic_write_text, file_lock
from praxis.storage.host_security import (
    dpapi_protect,
    dpapi_unprotect,
    harden_file_permissions,
    is_dpapi_available,
)

_MAX_DOTENV_BYTES = 262_144
_DPAPI_ENTROPY = b"praxis-secret-vault-v1"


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
    """Resolve API keys from os.environ -> DPAPI vault -> ~/.praxis/.env (never mutates env)."""

    def __init__(
        self,
        env_file: Path | None = None,
        *,
        dpapi_file: Path | None = None,
    ) -> None:
        self.env_file = env_file
        if dpapi_file is not None:
            self.dpapi_file: Path | None = dpapi_file
        elif env_file is not None:
            self.dpapi_file = env_file.parent / "secrets.dpapi.json"
        else:
            self.dpapi_file = None

    def _load_dpapi_map(self) -> dict[str, str]:
        if self.dpapi_file is None or not is_dpapi_available():
            return {}
        try:
            st = os.lstat(self.dpapi_file)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                return {}
            if st.st_size > _MAX_DOTENV_BYTES:
                return {}
            raw = self.dpapi_file.read_text(encoding="utf-8").strip()
            if not raw:
                return {}
            data = json.loads(raw)
            if not isinstance(data, dict):
                return {}
            out: dict[str, str] = {}
            for k, v in cast(dict[object, object], data).items():
                if isinstance(k, str) and isinstance(v, str) and v.startswith("dpapi:"):
                    out[k] = v
            return out
        except (OSError, ValueError):
            return {}

    def set_dpapi_secret(self, env_name: str, value: str) -> None:
        """Encrypt and persist a secret via Windows DPAPI into `secrets.dpapi.json`."""
        if not is_dpapi_available():
            raise ConfigError("Windows DPAPI secret vault is only available on Windows.")
        if self.dpapi_file is None:
            raise ConfigError("SecretResolver has no dpapi_file path configured.")
        clean_name = env_name.strip()
        clean_val = value.strip()
        if not clean_name or not clean_val:
            raise ConfigError("Secret name and value must not be empty.")
        enc = dpapi_protect(clean_val.encode("utf-8"), entropy=_DPAPI_ENTROPY)
        encoded = "dpapi:" + base64.b64encode(enc).decode("ascii")
        self.dpapi_file.parent.mkdir(parents=True, exist_ok=True)
        with file_lock(self.dpapi_file):
            entries = self._load_dpapi_map()
            entries[clean_name] = encoded
            atomic_write_text(
                self.dpapi_file,
                json.dumps(entries, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            )
            harden_file_permissions(self.dpapi_file)

    def delete_dpapi_secret(self, env_name: str) -> bool:
        """Delete a secret from `secrets.dpapi.json`, returning True if removed."""
        if self.dpapi_file is None or not self.dpapi_file.exists():
            return False
        clean_name = env_name.strip()
        with file_lock(self.dpapi_file):
            entries = self._load_dpapi_map()
            if clean_name not in entries:
                return False
            del entries[clean_name]
            atomic_write_text(
                self.dpapi_file,
                json.dumps(entries, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            )
            harden_file_permissions(self.dpapi_file)
            return True

    def list_dpapi_secret_names(self) -> list[str]:
        return sorted(self._load_dpapi_map().keys())

    def _get_from_dpapi(self, env_name: str) -> str | None:
        encoded = self._load_dpapi_map().get(env_name)
        if not encoded or not encoded.startswith("dpapi:"):
            return None
        try:
            blob = base64.b64decode(encoded[6:].encode("ascii"))
            val = dpapi_unprotect(blob, entropy=_DPAPI_ENTROPY).decode("utf-8").strip()
            return val or None
        except Exception:
            return None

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
        from_dpapi = self._get_from_dpapi(env_name)
        if from_dpapi:
            return from_dpapi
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
