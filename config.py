"""Central configuration. Every value can be overridden with an environment variable.

PowerShell example (applies to the current terminal only):
    $env:WHISPER_MODEL = "small"
    $env:FFMPEG_PATH = "C:\\path\\to\\ffmpeg\\bin"
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent


def _int_env(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


# --- Whisper ---------------------------------------------------------------
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base").strip() or "base"
# Empty = automatic language detection. Set e.g. "en", "hi" or "kn" to force one.
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "").strip() or None

# --- Upload / audio limits ---------------------------------------------------
MAX_UPLOAD_MB = _int_env("MAX_UPLOAD_MB", 100)
MAX_AUDIO_SECONDS = _int_env("MAX_AUDIO_SECONDS", 1800)   # 30 minutes
MIN_AUDIO_SECONDS = 0.3
FFMPEG_TIMEOUT_SECONDS = _int_env("FFMPEG_TIMEOUT_SECONDS", 180)

# --- FFmpeg ------------------------------------------------------------------
# Either the full path to ffmpeg(.exe) or the folder that contains it.
# If unset (or invalid) the backend searches PATH.
FFMPEG_PATH = os.getenv("FFMPEG_PATH", "").strip() or None

# Supported audio & video extensions. A file with no extension is allowed
# (e.g., browser or voice-note blobs) and validated via magic-byte + FFprobe/FFmpeg inspection.
ALLOWED_AUDIO_EXTENSIONS = frozenset(
    "wav mp3 m4a aac ogg opus flac amr wma 3gp aiff aif caf mka".split()
)
ALLOWED_VIDEO_EXTENSIONS = frozenset(
    "mp4 mov mkv avi webm 3gp mpeg".split()
)
ALLOWED_EXTENSIONS = ALLOWED_AUDIO_EXTENSIONS | ALLOWED_VIDEO_EXTENSIONS | frozenset({"mpga"})

# Executable, script, archive, and document extensions rejected immediately.
BLOCKED_EXECUTABLE_EXTENSIONS = frozenset(
    "exe dll sys drv com msi bat cmd ps1 vbs js py sh bash elf bin so dylib apk jar scr pif".split()
)

# --- CORS (local development) ------------------------------------------------
# Any localhost / 127.0.0.1 port is allowed (VS Code Live Server uses 5500).
# Add extra origins with CORS_ORIGINS="http://example:3000,http://other:8080".
CORS_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]

# --- Phase 2: NLP & ML risk classification ----------------------------------
RISK_MODEL_PATH = os.getenv(
    "RISK_MODEL_PATH", str(BASE_DIR / "models" / "risk_classifier.joblib")
).strip()
RISK_DATASET_PATH = os.getenv(
    "RISK_DATASET_PATH", str(BASE_DIR / "data" / "transcripts.csv")
).strip()
RISK_METRICS_PATH = os.getenv(
    "RISK_METRICS_PATH", str(BASE_DIR / "models" / "evaluation_metrics.json")
).strip()
MIN_TRANSCRIPT_WORDS_CONFIDENT = _int_env("MIN_TRANSCRIPT_WORDS_CONFIDENT", 4)

# --- Phase 3: SQLite history & PDF export -----------------------------------
HISTORY_DB_PATH = os.getenv(
    "HISTORY_DB_PATH", str(BASE_DIR / "data" / "truthlens_history.db")
).strip()
MAX_HISTORY_ITEMS = _int_env("MAX_HISTORY_ITEMS", 100)
