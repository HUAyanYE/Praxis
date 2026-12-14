"""Content-addressed externalized blob storage for multimodal attachments (M6a)."""

from __future__ import annotations

import contextlib
import hashlib
import mimetypes
import os
import re
import shutil
import stat
import tempfile
import time
from datetime import datetime
from pathlib import Path

from praxis.errors import PathTraversalError, PraxisError, SandboxError
from praxis.schemas.signal import AttachmentKind, AttachmentRef
from praxis.storage.atomic import file_lock
from praxis.storage.log_store import new_ulid
from praxis.storage.path_guard import safe_resolve_under
from praxis.workers.sandbox import ensure_info_exclude

ATTACHMENTS_WORKTREE_DIRNAME = ".praxis_attachments"
DEFAULT_MAX_BLOB_BYTES = 50 * 1024 * 1024
_SAFE_EXT_RE = re.compile(r"^\.[a-zA-Z0-9]{1,12}$")
_SAFE_STEM_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_WIN_RESERVED_NAMES = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)


class BlobStorageError(PraxisError):
    """Raised when storing, resolving, or staging an externalized media blob fails."""


def _sanitize_extension(path: Path) -> str:
    ext = path.suffix.lower()
    if _SAFE_EXT_RE.match(ext):
        return ext
    return ".bin"


def _sanitize_staged_filename(
    name: str,
    *,
    attachment_id: str,
    fallback_ext: str,
) -> str:
    """Build collision-free, Windows-safe staged filename preserving extension."""
    raw_path = Path(name) if name.strip() else Path(f"attachment{fallback_ext}")
    ext = _sanitize_extension(raw_path) if raw_path.suffix else fallback_ext
    stem = _SAFE_STEM_RE.sub("_", raw_path.stem).strip("._-")
    if not stem or stem.lower() in _WIN_RESERVED_NAMES:
        stem = "file"
    prefix = attachment_id[:8].lower()
    max_stem = max(8, 100 - len(prefix) - len(ext) - 1)
    return f"{prefix}_{stem[:max_stem]}{ext}"


def infer_attachment_kind(path: Path, mime_type: str | None = None) -> AttachmentKind:
    mt = (mime_type or mimetypes.guess_type(path.name)[0] or "").lower()
    if mt.startswith("image/"):
        return "image"
    if mt.startswith("audio/"):
        return "audio"
    if mt.startswith("video/"):
        return "video"
    ext = path.suffix.lower()
    if ext in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}:
        return "image"
    if ext in {".mp3", ".wav", ".m4a", ".ogg", ".flac"}:
        return "audio"
    if ext in {".mp4", ".mov", ".mkv", ".webm", ".avi"}:
        return "video"
    return "file"


class BlobStore:
    """Content-addressed blob storage at `~/.praxis/blobs/` (never pollutes Git WAL)."""

    def __init__(
        self,
        blobs_dir: Path,
        *,
        max_bytes: int = DEFAULT_MAX_BLOB_BYTES,
    ) -> None:
        self.blobs_dir = blobs_dir.expanduser().resolve()
        self.max_bytes = max_bytes

    def store_file(
        self,
        src_path: Path,
        *,
        now: datetime,
        kind: AttachmentKind | None = None,
        mime_type: str | None = None,
        caption: str = "",
    ) -> AttachmentRef:
        """Stream-hash and copy in a single pass (zero TOCTOU between hash and write)."""
        resolved_src = src_path.expanduser().resolve()
        if not resolved_src.is_file():
            raise BlobStorageError(f"Attachment source file not found: {resolved_src}")

        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".blob.",
            suffix=".tmp",
            dir=str(self.blobs_dir),
        )
        tmp_path = Path(tmp_name)
        hasher = hashlib.sha256()
        written = 0
        try:
            with os.fdopen(fd, "wb") as out_fh, resolved_src.open("rb") as in_fh:
                while True:
                    chunk = in_fh.read(65536)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > self.max_bytes:
                        raise BlobStorageError(
                            f"Attachment {resolved_src.name!r} exceeds limit "
                            f"({self.max_bytes} bytes)."
                        )
                    hasher.update(chunk)
                    out_fh.write(chunk)
                out_fh.flush()
                os.fsync(out_fh.fileno())

            digest = hasher.hexdigest()
            ext = _sanitize_extension(resolved_src)
            rel_posix = f"{digest[:2]}/{digest}{ext}"
            dest, norm_rel = safe_resolve_under(self.blobs_dir, rel_posix)
            dest.parent.mkdir(parents=True, exist_ok=True)

            with file_lock(dest):
                if dest.exists():
                    tmp_path.unlink(missing_ok=True)
                else:
                    delay = 0.015
                    for attempt in range(6):
                        try:
                            os.replace(tmp_path, dest)
                            break
                        except PermissionError:
                            if attempt + 1 >= 6:
                                raise
                            time.sleep(delay)
                            delay = min(delay * 2.0, 0.25)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
            raise

        detected_mime = (
            mime_type
            or mimetypes.guess_type(resolved_src.name)[0]
            or "application/octet-stream"
        )
        detected_kind = kind or infer_attachment_kind(resolved_src, detected_mime)
        return AttachmentRef(
            attachment_id=new_ulid(now),
            kind=detected_kind,
            mime_type=detected_mime[:120],
            size_bytes=written,
            sha256=f"sha256:{digest}",
            local_path=norm_rel,
            filename=resolved_src.name[:200],
            caption=caption.strip()[:400],
        )

    def make_url_ref(
        self,
        url: str,
        *,
        now: datetime,
        caption: str = "",
    ) -> AttachmentRef:
        clean_url = url.strip()
        return AttachmentRef(
            attachment_id=new_ulid(now),
            kind="url",
            mime_type="text/uri-list",
            size_bytes=0,
            url=clean_url,
            caption=caption.strip()[:400],
        )

    def resolve_blob_path(self, ref: AttachmentRef) -> Path:
        if ref.kind == "url" or not ref.local_path:
            raise BlobStorageError(f"Attachment {ref.attachment_id!r} has no local blob path.")
        try:
            resolved, _ = safe_resolve_under(self.blobs_dir, ref.local_path)
        except PathTraversalError as exc:
            raise BlobStorageError(str(exc)) from exc
        if not resolved.is_file():
            raise BlobStorageError(f"Blob missing on disk for {ref.attachment_id!r}: {resolved}")
        if ref.sha256:
            hasher = hashlib.sha256()
            with resolved.open("rb") as fh:
                while chunk := fh.read(65_536):
                    hasher.update(chunk)
            expected_digest = ref.sha256.removeprefix("sha256:").lower()
            actual_digest = hasher.hexdigest()
            if actual_digest != expected_digest:
                raise BlobStorageError(
                    f"Blob SHA-256 mismatch for {ref.attachment_id!r}: "
                    f"expected {expected_digest[:12]}..., got {actual_digest[:12]}..."
                )
        return resolved

    def stage_for_worker(self, ref: AttachmentRef, worktree_path: Path) -> Path:
        """Copy blob as a read-only attachment into `<worktree>/.praxis_attachments/`."""
        src_blob = self.resolve_blob_path(ref)
        wt_root = worktree_path.expanduser().resolve()
        if not wt_root.is_dir():
            raise BlobStorageError(f"Worktree path does not exist: {wt_root}")

        try:
            ensure_info_exclude(wt_root, f"{ATTACHMENTS_WORKTREE_DIRNAME}/")
        except SandboxError as exc:
            raise BlobStorageError(f"Failed to configure git exclude for worktree: {exc}") from exc

        dest_dir = wt_root / ATTACHMENTS_WORKTREE_DIRNAME
        dest_dir.mkdir(parents=True, exist_ok=True)
        ext = _sanitize_extension(src_blob)
        safe_name = _sanitize_staged_filename(
            ref.filename,
            attachment_id=ref.attachment_id,
            fallback_ext=ext,
        )
        target, _ = safe_resolve_under(dest_dir, safe_name, require_single_segment=True)
        if target.exists():
            with contextlib.suppress(OSError):
                os.chmod(target, stat.S_IWRITE | stat.S_IREAD)
        shutil.copy2(src_blob, target)
        with contextlib.suppress(OSError):
            os.chmod(target, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
        return target
