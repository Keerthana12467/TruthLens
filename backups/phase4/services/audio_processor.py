"""Validate an upload and normalize it to WAV / mono / 16 kHz using FFmpeg.

Use `normalized_audio()` as a context manager: the temporary directory (and the
uploaded audio inside it) is always deleted when the block exits.
"""
import logging
import os
import re
import shutil
import subprocess
import tempfile
import wave
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator, Optional

import config
from services.errors import ServiceError

log = logging.getLogger("truthlens.audio")
_CHUNK = 1024 * 1024


class AudioProcessingError(ServiceError):
    pass


@dataclass(frozen=True)
class NormalizedAudio:
    path: str            # valid only inside the `with` block
    display_name: str    # sanitized original filename, for display only
    duration_seconds: float


def _auto_detect_ffmpeg() -> Optional[str]:
    """Search common installation locations dynamically without hardcoded user paths."""
    if os.name == "nt":
        candidates: list[Path] = [
            Path("C:/ffmpeg/bin/ffmpeg.exe"),
        ]
        for env_var, rel in (
            ("ProgramFiles", ("ffmpeg", "bin", "ffmpeg.exe")),
            ("ProgramFiles(x86)", ("ffmpeg", "bin", "ffmpeg.exe")),
            ("ProgramData", ("chocolatey", "bin", "ffmpeg.exe")),
            ("LOCALAPPDATA", ("Microsoft", "WinGet", "Links", "ffmpeg.exe")),
        ):
            base = os.getenv(env_var)
            if base:
                candidates.append(Path(base).joinpath(*rel))

        home = Path.home()
        candidates.extend([
            home / "scoop" / "shims" / "ffmpeg.exe",
            home / "scoop" / "apps" / "ffmpeg" / "current" / "bin" / "ffmpeg.exe",
        ])

        local_app = os.getenv("LOCALAPPDATA")
        if local_app:
            winget_pkgs = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
            if winget_pkgs.is_dir():
                candidates.extend(sorted(winget_pkgs.glob("*/bin/ffmpeg.exe")))
                candidates.extend(sorted(winget_pkgs.glob("*/*/bin/ffmpeg.exe")))

        downloads = home / "Downloads"
        if downloads.is_dir():
            candidates.extend(sorted(downloads.glob("ffmpeg*/bin/ffmpeg.exe"), reverse=True))
            candidates.extend(sorted(downloads.glob("ffmpeg*/*/bin/ffmpeg.exe"), reverse=True))

        for candidate in candidates:
            try:
                if candidate.is_file():
                    return str(candidate)
            except OSError:
                continue
        return None

    for posix_path in ("/usr/local/bin/ffmpeg", "/opt/homebrew/bin/ffmpeg", "/usr/bin/ffmpeg"):
        p = Path(posix_path)
        if p.is_file():
            return str(p)
    return None


def find_ffmpeg() -> Optional[str]:
    """FFMPEG_PATH (file or folder) first, then PATH, then common install locations."""
    configured = config.FFMPEG_PATH
    if configured:
        p = Path(configured)
        if p.is_dir():
            for name in ("ffmpeg.exe", "ffmpeg"):
                if (p / name).is_file():
                    return str(p / name)
        elif p.is_file():
            return str(p)
        log.warning("FFMPEG_PATH is set but no ffmpeg executable was found there; searching PATH.")
    return shutil.which("ffmpeg") or _auto_detect_ffmpeg()


def sanitize_display_name(name: Optional[str]) -> str:
    """Strip any directory part (Windows or POSIX) and control characters."""
    base = re.split(r"[\\/]", name or "")[-1]
    base = re.sub(r"[\x00-\x1f\x7f]", "", base).strip()
    if not base or base in {".", ".."}:
        base = "recording"
    return base[:120]


def validated_extension(display_name: str) -> str:
    ext = os.path.splitext(display_name)[1].lower().lstrip(".")
    if not ext:
        return ""
    if ext not in config.ALLOWED_EXTENSIONS:
        raise AudioProcessingError(
            415, "unsupported_extension",
            f"Files of type '.{ext[:10]}' are not supported. Upload an audio or video recording "
            "(for example WAV, MP3, M4A, OGG, FLAC).",
        )
    return ext


def _save_upload(stream: BinaryIO, dest: str) -> None:
    if getattr(stream, "seekable", lambda: False)():
        stream.seek(0)
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    total = 0
    with open(dest, "wb") as out:
        while True:
            chunk = stream.read(_CHUNK)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise AudioProcessingError(
                    413, "file_too_large",
                    f"File too large. Maximum upload size is {config.MAX_UPLOAD_MB} MB.",
                )
            out.write(chunk)
    if total == 0:
        raise AudioProcessingError(400, "empty_file", "The uploaded file is empty.")


def _convert(ffmpeg: str, source: str, target: str) -> None:
    command = [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-protocol_whitelist", "file",          # block playlist files that point at URLs
        "-i", source,
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        "-t", str(config.MAX_AUDIO_SECONDS + 1),  # cap output so huge files cannot fill the disk
        target,
    ]
    try:
        proc = subprocess.run(
            command, capture_output=True, text=True, errors="replace",
            timeout=config.FFMPEG_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        raise AudioProcessingError(408, "conversion_timeout",
                                   "Audio conversion timed out. Try a shorter recording.")
    except OSError:
        log.exception("Could not start FFmpeg")
        raise AudioProcessingError(500, "ffmpeg_unavailable",
                                   "FFmpeg could not be started. Check the backend terminal.")
    if proc.returncode != 0 or not os.path.isfile(target) or os.path.getsize(target) < 100:
        log.warning("FFmpeg failed (code %s): %s", proc.returncode, (proc.stderr or "")[-500:])
        raise AudioProcessingError(
            415, "undecodable_audio",
            "This file could not be decoded as audio. It may be corrupted, encrypted or in an unsupported format.",
        )


def _wav_duration(path: str) -> float:
    try:
        with wave.open(path, "rb") as w:
            return w.getnframes() / float(w.getframerate())
    except (wave.Error, EOFError):
        log.exception("Normalized WAV could not be read")
        raise AudioProcessingError(415, "undecodable_audio",
                                   "This file could not be decoded as audio.")


@contextmanager
def normalized_audio(stream: BinaryIO, filename: Optional[str]) -> Iterator[NormalizedAudio]:
    display = sanitize_display_name(filename)
    ext = validated_extension(display)
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        log.error("FFmpeg not found. Set FFMPEG_PATH or add FFmpeg to PATH.")
        raise AudioProcessingError(
            500, "ffmpeg_not_found",
            "FFmpeg is not available to the backend. Add it to PATH or set FFMPEG_PATH (see README).",
        )
    # The uploaded name is never used on disk, which rules out path traversal.
    with tempfile.TemporaryDirectory(prefix="truthlens_", ignore_cleanup_errors=True) as tmp:
        source = os.path.join(tmp, "input" + ("." + ext if ext else ""))
        target = os.path.join(tmp, "normalized.wav")
        _save_upload(stream, source)
        _convert(ffmpeg, source, target)
        duration = _wav_duration(target)
        if duration < config.MIN_AUDIO_SECONDS:
            raise AudioProcessingError(422, "audio_too_short", "The recording is too short to analyze.")
        if duration > config.MAX_AUDIO_SECONDS:
            raise AudioProcessingError(
                413, "audio_too_long",
                f"The recording is longer than {config.MAX_AUDIO_SECONDS // 60} minutes. Upload a shorter clip.",
            )
        yield NormalizedAudio(path=target, display_name=display, duration_seconds=duration)
