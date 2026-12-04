"""Validate uploaded audio/video media and normalize audio to WAV / mono / 16 kHz.

Use `normalized_audio()` as a context manager: the temporary directory (and the
uploaded media inside it) is always deleted when the block exits.
"""
import json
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

_NON_MEDIA_DEMUXERS = frozenset({
    "tty", "image2", "image2pipe", "png_pipe", "jpeg_pipe", "bmp_pipe",
    "gif", "rawvideo", "data", "bin", "hls", "concat", "sdp",
})

_BLOCKED_TEXT_PREFIXES = (
    b"<!doctype", b"<html", b"<script", b"<svg", b"<?xml",
)


class AudioProcessingError(ServiceError):
    pass


@dataclass(frozen=True)
class MediaProbeInfo:
    container_format: str
    media_type: str                 # "audio" | "video"
    audio_codec: Optional[str]
    video_codec: Optional[str]
    has_video: bool
    duration_seconds: Optional[float]


@dataclass(frozen=True)
class NormalizedAudio:
    path: str                       # valid only inside the `with` block
    display_name: str               # sanitized original filename, for display only
    duration_seconds: float
    media_type: str = "audio"
    detected_format: str = "audio"
    audio_codec: Optional[str] = None
    has_video: bool = False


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


def find_ffprobe(ffmpeg_path: Optional[str] = None) -> Optional[str]:
    """Locate ffprobe alongside the resolved ffmpeg binary, or on PATH."""
    ff = ffmpeg_path or find_ffmpeg()
    if ff:
        sibling_dir = Path(ff).parent
        for name in ("ffprobe.exe", "ffprobe"):
            candidate = sibling_dir / name
            if candidate.is_file():
                return str(candidate)
    return shutil.which("ffprobe")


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
    if ext in config.BLOCKED_EXECUTABLE_EXTENSIONS:
        raise AudioProcessingError(
            415,
            "unsupported_executable",
            f"Files of type '.{ext[:10]}' are blocked for security. Upload a supported audio or video recording.",
        )
    if ext not in config.ALLOWED_EXTENSIONS:
        raise AudioProcessingError(
            415,
            "unsupported_extension",
            f"Files of type '.{ext[:10]}' are not supported. Supported formats include "
            "WAV, MP3, M4A, AAC, OGG, OPUS, FLAC, AMR, WMA, 3GP, MP4, MOV, MKV, AVI, and WEBM.",
        )
    return ext


def _validate_media_bytes(head: bytes) -> None:
    """Reject disguised executables, archives, documents, and scripts by magic bytes."""
    if not head:
        return
    # Valid AMR audio starts with "#!AMR" / "#!AMR-WB"; allow it before checking "#!" scripts.
    if head.startswith(b"#!AMR"):
        return

    if head.startswith(b"MZ"):
        raise AudioProcessingError(
            415,
            "invalid_media_content",
            "Executable binary content (EXE/DLL) is not allowed, even if renamed to a media extension.",
        )
    if head.startswith((b"\x7fELF", b"\xfe\xed\xfa\xce", b"\xfe\xed\xfa\xcf", b"\xce\xfa\xed\xfe", b"\xcf\xfa\xed\xfe")):
        raise AudioProcessingError(
            415,
            "invalid_media_content",
            "Executable or binary object content is not allowed.",
        )
    if head.startswith((b"PK\x03\x04", b"PK\x05\x06", b"Rar!", b"7z\xbc\xaf\x27\x1c", b"%PDF-", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1")):
        raise AudioProcessingError(
            415,
            "invalid_media_content",
            "This file appears to be an archive or document rather than audio or video media.",
        )

    stripped = head.lstrip().lower()
    if stripped.startswith(b"#!") or stripped.startswith(_BLOCKED_TEXT_PREFIXES):
        raise AudioProcessingError(
            415,
            "invalid_media_content",
            "Text, HTML, or script content is not valid audio or video media.",
        )


def _save_upload(stream: BinaryIO, dest: str) -> None:
    if getattr(stream, "seekable", lambda: False)():
        stream.seek(0)
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    total = 0
    checked_header = False
    with open(dest, "wb") as out:
        while True:
            chunk = stream.read(_CHUNK)
            if not chunk:
                break
            if not checked_header:
                _validate_media_bytes(chunk[:512])
                checked_header = True
            total += len(chunk)
            if total > limit:
                raise AudioProcessingError(
                    413,
                    "file_too_large",
                    f"File too large. Maximum upload size is {config.MAX_UPLOAD_MB} MB.",
                )
            out.write(chunk)
    if total == 0:
        raise AudioProcessingError(400, "empty_file", "The uploaded file is empty.")


def _probe_media(ffprobe: Optional[str], source: str) -> Optional[MediaProbeInfo]:
    """Inspect actual media container and streams using ffprobe when available."""
    if not ffprobe:
        return None
    command = [
        ffprobe, "-v", "error",
        "-protocol_whitelist", "file",
        "-show_format", "-show_streams",
        "-of", "json",
        source,
    ]
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=config.FFMPEG_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        raise AudioProcessingError(408, "conversion_timeout", "Media inspection timed out. Try a shorter file.")
    except OSError:
        log.warning("Could not run ffprobe; continuing directly with FFmpeg conversion.")
        return None

    if proc.returncode != 0 or not proc.stdout.strip():
        log.warning("FFprobe rejected input (code %s): %s", proc.returncode, (proc.stderr or "")[-400:])
        raise AudioProcessingError(
            415,
            "undecodable_audio",
            "This file is not a valid or readable audio/video recording.",
        )

    try:
        info = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None

    fmt = info.get("format") or {}
    format_name = str(fmt.get("format_name") or "").lower()
    format_parts = {part.strip() for part in format_name.split(",") if part.strip()}
    if format_parts and format_parts.issubset(_NON_MEDIA_DEMUXERS):
        raise AudioProcessingError(
            415,
            "invalid_media_content",
            "This file does not contain playable audio or video media.",
        )

    streams = info.get("streams") or []
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    video_streams = [s for s in streams if s.get("codec_type") == "video"]

    if not audio_streams:
        if video_streams:
            raise AudioProcessingError(
                422,
                "no_audio_stream",
                "This video file does not contain an audio track to transcribe.",
            )
        raise AudioProcessingError(
            415,
            "undecodable_audio",
            "No audio stream was found in this file.",
        )

    raw_dur = fmt.get("duration") or audio_streams[0].get("duration")
    duration: Optional[float] = None
    if raw_dur is not None:
        try:
            duration = float(raw_dur)
        except (TypeError, ValueError):
            duration = None

    if duration is not None and duration > config.MAX_AUDIO_SECONDS + 1:
        raise AudioProcessingError(
            413,
            "audio_too_long",
            f"The recording is longer than {config.MAX_AUDIO_SECONDS // 60} minutes. Upload a shorter clip.",
        )

    audio_codec = audio_streams[0].get("codec_name")
    video_codec = video_streams[0].get("codec_name") if video_streams else None
    has_video = bool(video_streams)
    media_type = "video" if has_video else "audio"

    return MediaProbeInfo(
        container_format=format_name or "unknown",
        media_type=media_type,
        audio_codec=str(audio_codec) if audio_codec else None,
        video_codec=str(video_codec) if video_codec else None,
        has_video=has_video,
        duration_seconds=duration,
    )


def _convert(ffmpeg: str, source: str, target: str) -> None:
    command = [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-protocol_whitelist", "file",          # block playlist files that point at URLs
        "-i", source,
        "-map", "0:a:0",                        # extract primary audio track from audio or video
        "-vn", "-sn", "-dn",                    # drop video, subtitle, and data streams
        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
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
            "This file could not be decoded as audio or video. It may be corrupted, encrypted, or in an unsupported format.",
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
    if getattr(stream, "seekable", lambda: False)():
        stream.seek(0)
        head = stream.read(512)
        stream.seek(0)
        if not head:
            raise AudioProcessingError(400, "empty_file", "The uploaded file is empty.")
        _validate_media_bytes(head)
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        log.error("FFmpeg not found. Set FFMPEG_PATH or add FFmpeg to PATH.")
        raise AudioProcessingError(
            500, "ffmpeg_not_found",
            "FFmpeg is not available to the backend. Add it to PATH or set FFMPEG_PATH (see README).",
        )
    ffprobe = find_ffprobe(ffmpeg)

    # The uploaded name is never used on disk, which rules out path traversal.
    with tempfile.TemporaryDirectory(prefix="truthlens_", ignore_cleanup_errors=True) as tmp:
        source = os.path.join(tmp, "input" + ("." + ext if ext else ""))
        target = os.path.join(tmp, "normalized.wav")
        _save_upload(stream, source)
        probe = _probe_media(ffprobe, source)
        _convert(ffmpeg, source, target)
        duration = _wav_duration(target)
        if duration < config.MIN_AUDIO_SECONDS:
            raise AudioProcessingError(422, "audio_too_short", "The recording is too short to analyze.")
        if duration > config.MAX_AUDIO_SECONDS:
            raise AudioProcessingError(
                413, "audio_too_long",
                f"The recording is longer than {config.MAX_AUDIO_SECONDS // 60} minutes. Upload a shorter clip.",
            )

        if probe:
            fmt_label = f"{probe.container_format} ({probe.audio_codec})" if probe.audio_codec else probe.container_format
            media_type = probe.media_type
            audio_codec = probe.audio_codec
            has_video = probe.has_video
        else:
            fmt_label = ext or "auto"
            media_type = "video" if ext in config.ALLOWED_VIDEO_EXTENSIONS else "audio"
            audio_codec = None
            has_video = media_type == "video"

        yield NormalizedAudio(
            path=target,
            display_name=display,
            duration_seconds=duration,
            media_type=media_type,
            detected_format=fmt_label,
            audio_codec=audio_codec,
            has_video=has_video,
        )
