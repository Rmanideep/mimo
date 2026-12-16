"""Immutable original media storage with SHA-256 hashing."""

import hashlib
from pathlib import Path
from datetime import datetime, timezone

from app.config import settings

_MIME_TO_EXT = {
    "audio/m4a": "m4a",
    "audio/mp4": "m4a",
    "audio/x-m4a": "m4a",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/webm": "webm",
    "audio/ogg": "ogg",
}


def compute_sha256(data: bytes) -> str:
    """Return hex SHA-256 digest of raw bytes or UTF-8 text."""
    return hashlib.sha256(data).hexdigest()


def _safe_extension(filename: str | None, mime_type: str | None) -> str:
    if mime_type and mime_type.lower() in _MIME_TO_EXT:
        return _MIME_TO_EXT[mime_type.lower()]
    if filename and "." in filename:
        ext = filename.rsplit(".", 1)[-1].lower()
        if ext.isalnum() and len(ext) <= 8:
            return ext
    return "m4a"


def save_original_audio(
    user_id: str,
    source_id: str,
    data: bytes,
    filename: str | None = None,
    mime_type: str | None = None,
    recorded_at: datetime | None = None,
) -> tuple[str, str]:
    """Persist raw audio bytes to the vault and return (relative_uri, sha256_hex)."""
    ts = recorded_at or datetime.now(timezone.utc)
    ext = _safe_extension(filename, mime_type)
    rel_path = Path(user_id) / f"{ts.year:04d}" / f"{ts.month:02d}" / f"{source_id}.{ext}"
    abs_path = (settings.vault_dir / rel_path).resolve()
    vault_root = settings.vault_dir.resolve()
    if not str(abs_path).startswith(str(vault_root)):
        raise ValueError("Invalid storage path")

    abs_path.parent.mkdir(parents=True, exist_ok=True)
    abs_path.write_bytes(data)
    return str(rel_path), compute_sha256(data)


def resolve_storage_path(storage_uri: str) -> Path:
    """Resolve a relative storage URI safely within the configured vault directory."""
    vault_root = settings.vault_dir.resolve()
    abs_path = (vault_root / storage_uri).resolve()
    if not str(abs_path).startswith(str(vault_root)):
        raise ValueError("Invalid storage URI")
    return abs_path


def delete_stored_file(storage_uri: str | None, secure_wipe: bool = True) -> None:
    """Securely wipe (optional zero-overwrite) and remove an original media file from disk."""
    if not storage_uri:
        return
    path = resolve_storage_path(storage_uri)
    if path.exists() and path.is_file():
        if secure_wipe:
            size = path.stat().st_size
            if size > 0:
                path.write_bytes(b"\x00" * size)
        path.unlink()
