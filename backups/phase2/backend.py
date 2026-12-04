"""TruthLens API entry point:  python -m uvicorn backend:app --reload --host 127.0.0.1 --port 8000

Phase 1: audio processing and transcription live in services/. The keyword rules
below are the ORIGINAL ones, kept unchanged until Phase 2 replaces them with the
NLP analyzer and risk engine.
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import config
from services import transcription
from services.audio_processor import find_ffmpeg, normalized_audio
from services.errors import ServiceError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("truthlens")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load Whisper once at startup. A failure is logged and reported by /health;
    # /analyze will retry loading on the next request.
    try:
        transcription.load_model()
    except ServiceError:
        log.warning("Whisper is not ready; see the error above.")
    if not find_ffmpeg():
        log.warning("FFmpeg not found. Add it to PATH or set FFMPEG_PATH.")
    yield


app = FastAPI(title="TruthLens Audio Analysis API", version="2.0-phase1", lifespan=lifespan)

# Local development only: localhost / 127.0.0.1 on any port.
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_origin_regex=config.CORS_ORIGIN_REGEX,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(ServiceError)
async def service_error_handler(request, exc: ServiceError):
    # The frontend reads `detail`, so keep that key.
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message, "code": exc.code})


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request, exc: RequestValidationError):
    # FastAPI's default `detail` is a list, which the frontend would show as "[object Object]".
    return JSONResponse(
        status_code=422,
        content={"detail": "Invalid request. Send the audio as multipart form data in a field named 'file'.",
                 "code": "invalid_request"},
    )


# ---------------------------------------------------------------------------
# ORIGINAL keyword rules (unchanged). Prototype heuristic, not a validated model.
# ---------------------------------------------------------------------------
PATTERNS = {
    "Urgency or pressure": [
        "immediately", "right now", "urgent", "within 24 hours",
        "act now", "last chance", "today only"
    ],
    "Threat or intimidation": [
        "account will be blocked", "account will be suspended",
        "you will be arrested", "police are coming", "permanently closed",
        "legal action", "you will be jailed"
    ],
    "Credential or payment request": [
        "share your otp", "tell me your otp", "password", "banking pin",
        "send money", "transfer money", "pay now", "card number"
    ],
    "Suspicious link or verification request": [
        "click this link", "verify your account", "update your kyc",
        "confirm your details", "open this link"
    ],
    "Impersonation cue": [
        "i am calling from your bank", "from the police department",
        "from customer support", "your account has been compromised"
    ],
}


def assess_transcript(transcript: str):
    text = transcript.lower()
    found = []
    for category, phrases in PATTERNS.items():
        matches = [phrase for phrase in phrases if phrase in text]
        if matches:
            found.append({"category": category, "matches": matches})
    # Transparent heuristic score for prototype display, not a probability.
    score = min(100, sum(min(2, len(item["matches"])) * 14 for item in found))
    if score >= 56:
        level = "HIGH"
        summary = "Several configured warning patterns were found. Verify independently before taking action."
    elif score >= 28:
        level = "MODERATE"
        summary = "Some warning patterns were found. Review the highlighted cues and verify the caller."
    else:
        level = "LOW"
        summary = "Few or no configured warning phrases were found. This does not guarantee the call is safe."
    flags = [item["category"] + ": " + ", ".join(item["matches"]) for item in found]
    advice = (
        "Do not share OTPs, passwords, PINs or transfer money because of pressure. "
        "End the call if necessary and contact the organization or person using a trusted number you find independently."
    )
    return {
        "risk_score": score,
        "risk_level": level,
        "summary": summary,
        "flags": flags,
        "advice": advice,
        "matched_patterns": found,
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    return {
        "service": "TruthLens Audio Analysis API",
        "status": "ok",
        "health": "/health",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "TruthLens Audio Analysis API",
        "ffmpeg_available": find_ffmpeg() is not None,
        "whisper_model": config.WHISPER_MODEL,
        "model_loaded": transcription.is_model_loaded(),
    }


# A plain `def` (not `async def`) so FastAPI runs the blocking FFmpeg/Whisper work in a
# worker thread instead of freezing the whole server while a file is processed.
@app.post("/analyze")
def analyze_audio(file: UploadFile = File(...)):
    try:
        with normalized_audio(file.file, file.filename) as audio:
            spoken = transcription.transcribe(audio.path)
            display_name = audio.display_name
        assessment = assess_transcript(spoken.text)
        return {
            "filename": display_name,
            "converted_to": "WAV, mono, 16 kHz",
            "language": spoken.language,
            "transcript": spoken.text,
            **assessment,
            "disclaimer": "Prototype heuristic only; not a validated fraud prediction or probability.",
        }
    except ServiceError:
        raise
    except Exception:
        log.exception("Unexpected error during analysis")
        raise ServiceError(500, "internal_error", "Unexpected server error. Check the backend terminal.")
