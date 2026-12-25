"""Security utilities for upload validation, ZIP hardening, CSV sanitization, and temp files."""

from __future__ import annotations

import io
import os
import posixpath
import re
import stat
import tempfile
import threading
import zipfile
from collections import deque
from pathlib import Path
from typing import Any

from PIL import Image

MAX_IMAGE_UPLOAD_BYTES: int = 10 * 1024 * 1024  # 10 MiB
MAX_ZIP_UPLOAD_BYTES: int = 50 * 1024 * 1024  # 50 MiB
MAX_ZIP_UNCOMPRESSED_BYTES: int = 150 * 1024 * 1024  # 150 MiB
MAX_ZIP_MEMBER_BYTES: int = 10 * 1024 * 1024  # 10 MiB
MAX_ZIP_ENTRIES: int = 100
MAX_ZIP_TOTAL_ENTRIES: int = 500
MAX_ZIP_COMPRESSION_RATIO: float = 100.0
MIN_RATIO_CHECK_UNCOMPRESSED_BYTES: int = 1024 * 1024  # 1 MiB (avoids false positives on tiny PNGs)
MAX_IMAGE_PIXELS: int = 25_000_000  # 25 MP (~75 MiB raw RGB)
MAX_IMAGE_DIMENSION: int = 8192
MAX_TRACKED_TEMP_FILES: int = 64

ALLOWED_IMAGE_FORMATS: frozenset[str] = frozenset({"JPEG", "PNG", "WEBP", "BMP"})
ALLOWED_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})
ALLOWED_TTS_VOICES: frozenset[str] = frozenset(
    {
        "vi-VN-HoaiMyNeural",
        "vi-VN-NamMinhNeural",
    }
)

_WINDOWS_DRIVE_RE = re.compile(r"^[a-zA-Z]:")
_CSV_FORMULA_PREFIXES: tuple[str, ...] = ("=", "+", "-", "@", "\t", "\r", "\n")
_DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:7860",
    "http://127.0.0.1:7860",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
)

_PIL_PIXEL_LIMIT_LOCK = threading.Lock()
_TEMP_FILES_LOCK = threading.Lock()
_TRACKED_TEMP_FILES: deque[Path] = deque()


def _format_byte_limit(max_bytes: int) -> str:
    if max_bytes >= 1024 * 1024 and max_bytes % (1024 * 1024) == 0:
        return f"{max_bytes // (1024 * 1024)} MiB"
    if max_bytes >= 1024 * 1024:
        return f"{max_bytes / (1024 * 1024):.1f} MiB"
    if max_bytes >= 1024:
        return f"{max_bytes // 1024} KiB"
    return f"{max_bytes} bytes"


class UploadSecurityError(ValueError):
    """Safe, structured validation error raised for unsafe or malformed user uploads."""

    def __init__(self, public_message: str, status_code: int = 400) -> None:
        super().__init__(public_message)
        self.public_message = public_message
        self.status_code = status_code


def detect_image_magic(raw_bytes: bytes) -> str | None:
    """Detect allowed image format strictly from magic file signature bytes."""
    if len(raw_bytes) < 4:
        return None
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "WEBP"
    if raw_bytes[:2] == b"BM":
        return "BMP"
    return None


async def read_upload_bounded(
    upload_file: Any,
    max_bytes: int,
    chunk_size: int = 65536,
) -> bytes:
    """Stream-read a FastAPI/Starlette UploadFile with a strict memory cap (HTTP 413 on overflow)."""
    buf = bytearray()
    while True:
        chunk = await upload_file.read(chunk_size)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise UploadSecurityError(
                f"Uploaded file exceeds maximum allowed size of {_format_byte_limit(max_bytes)}.",
                status_code=413,
            )
    if not buf:
        raise UploadSecurityError("Uploaded file is empty.", status_code=400)
    return bytes(buf)


def read_file_bounded(
    path: str | Path,
    max_bytes: int,
    chunk_size: int = 65536,
) -> bytes:
    """Read a local uploaded file with strict pre-check and streaming cap."""
    p = Path(path)
    if not p.is_file():
        raise UploadSecurityError("Uploaded file was not found.", status_code=400)
    if p.stat().st_size > max_bytes:
        raise UploadSecurityError(
            f"Uploaded file exceeds maximum allowed size of {_format_byte_limit(max_bytes)}.",
            status_code=413,
        )
    buf = bytearray()
    with p.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise UploadSecurityError(
                    f"Uploaded file exceeds maximum allowed size of {_format_byte_limit(max_bytes)}.",
                    status_code=413,
                )
    if not buf:
        raise UploadSecurityError("Uploaded file is empty.", status_code=400)
    return bytes(buf)


def validate_and_load_image(
    raw_bytes: bytes,
    *,
    max_bytes: int = MAX_IMAGE_UPLOAD_BYTES,
    max_pixels: int = MAX_IMAGE_PIXELS,
    max_dimension: int = MAX_IMAGE_DIMENSION,
) -> Image.Image:
    """Validate magic signature, size, dimensions, integrity, and decode image safely to RGB."""
    if not raw_bytes:
        raise UploadSecurityError("Empty image upload.", status_code=400)
    if len(raw_bytes) > max_bytes:
        raise UploadSecurityError(
            f"Image exceeds maximum allowed size of {_format_byte_limit(max_bytes)}.",
            status_code=413,
        )

    detected_fmt = detect_image_magic(raw_bytes)
    if detected_fmt is None or detected_fmt not in ALLOWED_IMAGE_FORMATS:
        raise UploadSecurityError(
            "Unsupported image format. Allowed formats: JPEG, PNG, WEBP, BMP.",
            status_code=415,
        )

    with _PIL_PIXEL_LIMIT_LOCK:
        prev_limit = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = max_pixels
        try:
            with Image.open(io.BytesIO(raw_bytes)) as probe:
                fmt = (probe.format or "").upper()
                if fmt not in ALLOWED_IMAGE_FORMATS:
                    raise UploadSecurityError(
                        "Unsupported image format. Allowed formats: JPEG, PNG, WEBP, BMP.",
                        status_code=415,
                    )
                width, height = probe.size
                if width <= 0 or height <= 0:
                    raise UploadSecurityError("Invalid image dimensions.", status_code=400)
                if width > max_dimension or height > max_dimension or (width * height) > max_pixels:
                    raise UploadSecurityError(
                        f"Image dimensions ({width}x{height}) exceed safety limits.",
                        status_code=400,
                    )
                probe.verify()

            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.load()
                rgb = img.convert("RGB")
                # Copy pixel data into a fresh RGB buffer to strip trailing/ancillary metadata payloads
                clean = Image.new("RGB", rgb.size)
                clean.paste(rgb)
                return clean
        except UploadSecurityError:
            raise
        except Image.DecompressionBombError as exc:
            raise UploadSecurityError("Image exceeds decompression safety limits.", status_code=400) from exc
        except Exception as exc:
            raise UploadSecurityError("Invalid or corrupted image file.", status_code=400) from exc
        finally:
            Image.MAX_IMAGE_PIXELS = prev_limit


def validate_zip_member_path(name: str) -> str:
    """Validate a ZIP archive entry path against Zip Slip, absolute paths, and control bytes."""
    if not name or any(ord(ch) < 32 or ord(ch) == 127 for ch in name):
        raise UploadSecurityError("Archive contains an invalid filename.", status_code=400)
    if _WINDOWS_DRIVE_RE.match(name):
        raise UploadSecurityError("Archive contains an unsafe drive path.", status_code=400)
    normalized_raw = name.replace("\\", "/")
    if normalized_raw.startswith("/"):
        raise UploadSecurityError("Archive contains an absolute path.", status_code=400)
    parts = [p for p in normalized_raw.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise UploadSecurityError("Archive contains a path traversal entry.", status_code=400)
    clean_rel = posixpath.normpath("/".join(parts))
    if clean_rel.startswith("..") or clean_rel.startswith("/"):
        raise UploadSecurityError("Archive contains a path traversal entry.", status_code=400)
    return clean_rel


def iter_safe_zip_images(
    zip_bytes: bytes,
    *,
    max_zip_bytes: int = MAX_ZIP_UPLOAD_BYTES,
    max_uncompressed_bytes: int = MAX_ZIP_UNCOMPRESSED_BYTES,
    max_member_bytes: int = MAX_ZIP_MEMBER_BYTES,
    max_entries: int = MAX_ZIP_ENTRIES,
    max_total_entries: int | None = None,
    max_compression_ratio: float = MAX_ZIP_COMPRESSION_RATIO,
    max_image_pixels: int = MAX_IMAGE_PIXELS,
    max_image_dimension: int = MAX_IMAGE_DIMENSION,
) -> list[tuple[str, Image.Image]]:
    """Safely validate and decode RGB images from an untrusted ZIP archive in memory."""
    if not zip_bytes:
        raise UploadSecurityError("Uploaded ZIP archive is empty.", status_code=400)
    if len(zip_bytes) > max_zip_bytes:
        raise UploadSecurityError(
            f"ZIP archive exceeds maximum allowed size of {_format_byte_limit(max_zip_bytes)}.",
            status_code=413,
        )
    if not (zip_bytes.startswith(b"PK\x03\x04") or zip_bytes.startswith(b"PK\x05\x06")):
        raise UploadSecurityError("Invalid ZIP archive signature.", status_code=415)

    images: list[tuple[str, Image.Image]] = []
    compressed_total = max(1, len(zip_bytes))
    declared_uncompressed = 0
    actual_uncompressed = 0
    total_entry_cap = (
        int(max_total_entries)
        if max_total_entries is not None
        else max(int(max_entries) * 5, MAX_ZIP_TOTAL_ENTRIES)
    )

    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            raw_infos = zf.infolist()
            if len(raw_infos) > total_entry_cap:
                raise UploadSecurityError(
                    f"Archive exceeds maximum allowed total entry count ({total_entry_cap}).",
                    status_code=400,
                )
            infos = sorted(raw_infos, key=lambda info: info.filename)
            for info in infos:
                if info.is_dir() or info.filename.endswith("/"):
                    continue
                if info.flag_bits & 0x1:
                    raise UploadSecurityError(
                        "Encrypted ZIP archives are not supported.", status_code=400
                    )
                unix_mode = info.external_attr >> 16
                if stat.S_ISLNK(unix_mode) or (
                    unix_mode
                    and (
                        stat.S_ISFIFO(unix_mode)
                        or stat.S_ISBLK(unix_mode)
                        or stat.S_ISCHR(unix_mode)
                        or stat.S_ISSOCK(unix_mode)
                    )
                ):
                    raise UploadSecurityError(
                        "Archive contains symbolic links or special device entries, which are not permitted.",
                        status_code=400,
                    )

                safe_name = validate_zip_member_path(info.filename)
                if safe_name.startswith("__MACOSX/") or "/__MACOSX/" in safe_name:
                    continue
                if Path(safe_name).suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
                    continue

                if len(images) >= max_entries:
                    raise UploadSecurityError(
                        f"Archive exceeds maximum allowed image count ({max_entries}).",
                        status_code=400,
                    )

                if info.file_size > max_member_bytes:
                    raise UploadSecurityError(
                        f"Archive image exceeds per-file limit ({_format_byte_limit(max_member_bytes)}).",
                        status_code=413,
                    )
                member_comp_size = max(1, int(info.compress_size))
                if (
                    info.file_size > MIN_RATIO_CHECK_UNCOMPRESSED_BYTES
                    and (info.file_size / member_comp_size) > max_compression_ratio
                ):
                    raise UploadSecurityError(
                        "Archive member exhibits a suspicious compression ratio (possible ZIP bomb).",
                        status_code=400,
                    )
                declared_uncompressed += max(0, int(info.file_size))
                if declared_uncompressed > max_uncompressed_bytes:
                    raise UploadSecurityError(
                        "Archive uncompressed size exceeds safety limits.",
                        status_code=413,
                    )
                if (
                    declared_uncompressed > MIN_RATIO_CHECK_UNCOMPRESSED_BYTES
                    and (declared_uncompressed / compressed_total) > max_compression_ratio
                ):
                    raise UploadSecurityError(
                        "Archive exhibits a suspicious compression ratio (possible ZIP bomb).",
                        status_code=400,
                    )

                # Stream bounded read so spoofed ZIP central-directory sizes cannot bypass caps
                with zf.open(info, "r") as member_fp:
                    member_bytes = member_fp.read(max_member_bytes + 1)
                if len(member_bytes) > max_member_bytes:
                    raise UploadSecurityError(
                        "Archive member exceeded streaming size limit.",
                        status_code=413,
                    )
                if (
                    len(member_bytes) > MIN_RATIO_CHECK_UNCOMPRESSED_BYTES
                    and (len(member_bytes) / member_comp_size) > max_compression_ratio
                ):
                    raise UploadSecurityError(
                        "Archive member exhibits a suspicious compression ratio (possible ZIP bomb).",
                        status_code=400,
                    )
                actual_uncompressed += len(member_bytes)
                if actual_uncompressed > max_uncompressed_bytes:
                    raise UploadSecurityError(
                        "Archive uncompressed size exceeded safety limits.",
                        status_code=413,
                    )
                if (
                    actual_uncompressed > MIN_RATIO_CHECK_UNCOMPRESSED_BYTES
                    and (actual_uncompressed / compressed_total) > max_compression_ratio
                ):
                    raise UploadSecurityError(
                        "Archive exhibits a suspicious compression ratio (possible ZIP bomb).",
                        status_code=400,
                    )

                img = validate_and_load_image(
                    member_bytes,
                    max_bytes=max_member_bytes,
                    max_pixels=max_image_pixels,
                    max_dimension=max_image_dimension,
                )
                images.append((safe_name, img))
    except UploadSecurityError:
        raise
    except zipfile.BadZipFile as exc:
        raise UploadSecurityError("Invalid or corrupted ZIP archive.", status_code=400) from exc
    except Exception as exc:
        raise UploadSecurityError("Failed to safely process ZIP archive.", status_code=400) from exc

    return images


def sanitize_csv_cell(value: str) -> str:
    """Neutralize spreadsheet formula injection and row-splitting newlines (OWASP CSV defense)."""
    if not value:
        return ""
    flat = value.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    stripped = flat.lstrip()
    if (
        (flat and flat[0] in _CSV_FORMULA_PREFIXES)
        or (value[0] in _CSV_FORMULA_PREFIXES)
        or (stripped and stripped[0] in _CSV_FORMULA_PREFIXES)
    ):
        return "'" + flat
    return flat


def create_private_temp_file(prefix: str, suffix: str) -> Path:
    """Create a unique, unpredictable temporary file path and prune old tracked files."""
    fd, tmp_path = tempfile.mkstemp(prefix=prefix, suffix=suffix)
    os.close(fd)
    path = Path(tmp_path)
    with _TEMP_FILES_LOCK:
        _TRACKED_TEMP_FILES.append(path)
        while len(_TRACKED_TEMP_FILES) > MAX_TRACKED_TEMP_FILES:
            oldest = _TRACKED_TEMP_FILES.popleft()
            try:
                oldest.unlink(missing_ok=True)
            except OSError:
                pass
    return path


def parse_cors_origins(env_value: str | None) -> list[str]:
    """Parse explicit CORS origin allowlist from env, falling back to safe local defaults."""
    if not env_value or not env_value.strip():
        return list(_DEFAULT_CORS_ORIGINS)
    origins = [o.strip() for o in env_value.split(",") if o.strip() and o.strip() != "*"]
    return origins or list(_DEFAULT_CORS_ORIGINS)
