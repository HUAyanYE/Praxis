"""OS-native host file security: Windows DPAPI, NTFS ACL tightening, and HMAC key store."""

from __future__ import annotations

import base64
import contextlib
import ctypes
import ctypes.wintypes
import os
import secrets
import stat
import subprocess
import sys
from pathlib import Path

from praxis.storage.atomic import atomic_write_text, file_lock

_cached_win_user_spec: str | None = None


class _DataBlob(ctypes.Structure):
    _fields_ = [
        ("cbData", ctypes.wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def is_dpapi_available() -> bool:
    """Return True when Windows DPAPI (`crypt32.dll`) is available on this host."""
    return sys.platform == "win32"


def dpapi_protect(plaintext: bytes, *, entropy: bytes = b"praxis-host-dpapi-v1") -> bytes:
    """Encrypt bytes for the current Windows user account via native `CryptProtectData`."""
    if sys.platform != "win32":
        raise RuntimeError("Windows DPAPI is only available on win32.")
    crypt32 = ctypes.windll.crypt32  # type: ignore[attr-defined]
    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]

    in_buf = ctypes.create_string_buffer(plaintext, len(plaintext))
    in_blob = _DataBlob(len(plaintext), in_buf)
    ent_buf = ctypes.create_string_buffer(entropy, len(entropy))
    ent_blob = _DataBlob(len(entropy), ent_buf)
    out_blob = _DataBlob()

    # CRYPTPROTECT_UI_FORBIDDEN = 0x1
    ok = crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        "PraxisHostSecret",
        ctypes.byref(ent_blob),
        None,
        None,
        0x1,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise OSError(f"CryptProtectData failed with Win32 error {ctypes.GetLastError()}")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def dpapi_unprotect(ciphertext: bytes, *, entropy: bytes = b"praxis-host-dpapi-v1") -> bytes:
    """Decrypt bytes previously encrypted by `dpapi_protect` for the current Windows user."""
    if sys.platform != "win32":
        raise RuntimeError("Windows DPAPI is only available on win32.")
    crypt32 = ctypes.windll.crypt32  # type: ignore[attr-defined]
    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]

    in_buf = ctypes.create_string_buffer(ciphertext, len(ciphertext))
    in_blob = _DataBlob(len(ciphertext), in_buf)
    ent_buf = ctypes.create_string_buffer(entropy, len(entropy))
    ent_blob = _DataBlob(len(entropy), ent_buf)
    out_blob = _DataBlob()

    ok = crypt32.CryptUnprotectData(
        ctypes.byref(in_blob),
        None,
        ctypes.byref(ent_blob),
        None,
        None,
        0x1,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise OSError(f"CryptUnprotectData failed with Win32 error {ctypes.GetLastError()}")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def _current_windows_acl_principal() -> str | None:
    global _cached_win_user_spec
    if _cached_win_user_spec is not None:
        return _cached_win_user_spec or None
    try:
        res = subprocess.run(
            ["whoami", "/user", "/fo", "csv", "/nh"],
            check=False,
            capture_output=True,
            text=True,
            timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if res.returncode == 0:
            parts = [p.strip().strip('"') for p in res.stdout.strip().split(",")]
            if len(parts) >= 2 and parts[1].startswith("S-1-"):
                _cached_win_user_spec = f"*{parts[1]}"
                return _cached_win_user_spec
    except Exception:
        pass
    user = os.environ.get("USERNAME", "").strip()
    domain = os.environ.get("USERDOMAIN", "").strip()
    if user:
        _cached_win_user_spec = f"{domain}\\{user}" if domain else user
        return _cached_win_user_spec
    _cached_win_user_spec = ""
    return None


def harden_file_permissions(path: Path) -> None:
    """Restrict file access to the current OS user (chmod 0600 on POSIX, NTFS ACL on Windows)."""
    if not path.exists():
        return
    if sys.platform != "win32":
        with contextlib.suppress(OSError):
            os.chmod(path, 0o600)
        return
    principal = _current_windows_acl_principal()
    if not principal:
        return
    with contextlib.suppress(Exception):
        subprocess.run(
            [
                "icacls",
                str(path),
                "/inheritance:r",
                "/grant:r",
                f"{principal}:(F)",
            ],
            check=False,
            capture_output=True,
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )


def integrity_key_path_for(home: Path) -> Path:
    return home.expanduser().resolve() / ".integrity.key"


def load_or_create_integrity_key(home: Path) -> bytes:
    """Load or create a 256-bit host HMAC integrity key for approvals & leases (H1/H2)."""
    key_path = integrity_key_path_for(home)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(key_path):
        if key_path.exists():
            st = os.lstat(key_path)
            if not stat.S_ISLNK(st.st_mode) and stat.S_ISREG(st.st_mode):
                raw_text = key_path.read_text(encoding="utf-8").strip()
                if raw_text.startswith("dpapi:") and sys.platform == "win32":
                    blob = base64.b64decode(raw_text[6:].encode("ascii"))
                    key = dpapi_unprotect(blob, entropy=b"praxis-integrity-key-v1")
                    if len(key) == 32:
                        return key
                elif raw_text.startswith("raw:"):
                    key = base64.b64decode(raw_text[4:].encode("ascii"))
                    if len(key) == 32:
                        return key

        new_key = secrets.token_bytes(32)
        if sys.platform == "win32":
            enc = dpapi_protect(new_key, entropy=b"praxis-integrity-key-v1")
            payload = "dpapi:" + base64.b64encode(enc).decode("ascii")
        else:
            payload = "raw:" + base64.b64encode(new_key).decode("ascii")
        atomic_write_text(key_path, payload + "\n")
        harden_file_permissions(key_path)
        return new_key
