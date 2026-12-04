"""TruthLens API entry point:  python -m uvicorn backend:app --reload --host 127.0.0.1 --port 8000

Phase 2: audio processing, Whisper transcription, NLP suspicious-pattern detection,
and TF-IDF + Logistic Regression risk classification live in services/.
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import config
from services import ml_classifier, risk_engine, transcription
from services.audio_processor import find_ffmpeg, normalized_audio
from services.errors import ServiceError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("truthlens")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load Whisper and the risk classifier once at startup. Failures are logged and
    # reported by /health; /analyze retries Whisper loading on the next request.
    try:
        transcription.load_model()
    except ServiceError:
        log.warning("Whisper is not ready; see the error above.")
    if not find_ffmpeg():
        log.warning("FFmpeg not found. Add it to PATH or set FFMPEG_PATH.")
    ml_classifier.get_classifier()
    yield


app = FastAPI(title="TruthLens Audio Analysis API", version="2.0-phase2", lifespan=lifespan)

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
        content={
            "detail": "Invalid request. Send the audio as multipart form data in a field named 'file'.",
            "code": "invalid_request",
        },
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    return {
        "service": "TruthLens Audio Analysis API",
        "version": "2.0-phase2",
        "status": "ok",
        "health": "/health",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    bundle = ml_classifier.get_classifier()
    return {
        "status": "ok",
        "service": "TruthLens Audio Analysis API",
        "ffmpeg_available": find_ffmpeg() is not None,
        "whisper_model": config.WHISPER_MODEL,
        "model_loaded": transcription.is_model_loaded(),
        "ml_model_source": bundle.model_source,
        "ml_is_demo_fallback": bundle.is_demo_fallback,
        "ml_trained_on_real_dataset": bundle.trained_on_real_dataset,
    }


# A plain `def` (not `async def`) so FastAPI runs the blocking FFmpeg/Whisper work in a
# worker thread instead of freezing the whole server while a file is processed.
@app.post("/analyze")
def analyze_audio(file: UploadFile = File(...)):
    try:
        with normalized_audio(file.file, file.filename) as audio:
            spoken = transcription.transcribe(audio.path)
            display_name = audio.display_name
        assessment = risk_engine.assess_transcript(spoken.text, language=spoken.language)
        return {
            "filename": display_name,
            "converted_to": "WAV, mono, 16 kHz",
            "language": spoken.language,
            "transcript": spoken.text,
            **assessment,
        }
    except ServiceError:
        raise
    except Exception:
        log.exception("Unexpected error during analysis")
        raise ServiceError(500, "internal_error", "Unexpected server error. Check the backend terminal.")
