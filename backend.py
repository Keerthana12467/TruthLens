"""TruthLens API entry point:  python -m uvicorn backend:app --reload --host 127.0.0.1 --port 8000

Phase 3: audio processing, Whisper transcription, NLP + ML risk assessment,
SQLite analysis history, and ReportLab PDF safety report export live in services/.
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

import config
from services import history_store, ml_classifier, pdf_reporter, risk_engine, transcription
from services.audio_processor import find_ffmpeg, find_ffprobe, normalized_audio
from services.errors import ServiceError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("truthlens")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize storage, ML classifier, and Whisper once at startup.
    try:
        history_store.init_db()
    except ServiceError:
        log.warning("Analysis history database could not be initialized at startup.")
    try:
        transcription.load_model()
    except ServiceError:
        log.warning("Whisper is not ready; see the error above.")
    if not find_ffmpeg():
        log.warning("FFmpeg not found. Add it to PATH or set FFMPEG_PATH.")
    ml_classifier.get_classifier()
    yield


app = FastAPI(title="TruthLens Audio Analysis API", version="2.0-phase3", lifespan=lifespan)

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
async def service_error_handler(request: Request, exc: ServiceError):
    # The frontend reads `detail`, so keep that key.
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message, "code": exc.code})


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    # FastAPI's default `detail` is a list, which the frontend would show as "[object Object]".
    if request.url.path == "/analyze":
        message = "Invalid request. Send the audio as multipart form data in a field named 'file'."
    else:
        message = "Invalid request parameters."
    return JSONResponse(status_code=422, content={"detail": message, "code": "invalid_request"})


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    return {
        "service": "TruthLens Audio Analysis API",
        "version": "2.0-phase3",
        "status": "ok",
        "health": "/health",
        "history": "/history",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    bundle = ml_classifier.get_classifier()
    try:
        history_count = history_store.count_analyses()
        history_ready = True
    except ServiceError:
        history_count = None
        history_ready = False

    ffmpeg_path = find_ffmpeg()
    return {
        "status": "ok",
        "service": "TruthLens Audio Analysis API",
        "ffmpeg_available": ffmpeg_path is not None,
        "ffprobe_available": find_ffprobe(ffmpeg_path) is not None,
        "supported_formats": sorted(config.ALLOWED_EXTENSIONS),
        "whisper_model": config.WHISPER_MODEL,
        "model_loaded": transcription.is_model_loaded(),
        "ml_model_source": bundle.model_source,
        "ml_is_demo_fallback": bundle.is_demo_fallback,
        "ml_trained_on_real_dataset": bundle.trained_on_real_dataset,
        "history_db_ready": history_ready,
        "history_count": history_count,
    }


# A plain `def` (not `async def`) so FastAPI runs the blocking FFmpeg/Whisper work in a
# worker thread instead of freezing the whole server while a file is processed.
@app.post("/analyze")
def analyze_audio(file: UploadFile = File(...)):
    try:
        with normalized_audio(file.file, file.filename) as audio:
            spoken = transcription.transcribe(audio.path)
            display_name = audio.display_name
            media_type = audio.media_type
            detected_format = audio.detected_format
            duration_seconds = round(audio.duration_seconds, 2)
        assessment = risk_engine.assess_transcript(spoken.text, language=spoken.language)
        payload = {
            "filename": display_name,
            "media_type": media_type,
            "detected_format": detected_format,
            "duration_seconds": duration_seconds,
            "converted_to": "WAV, mono, 16 kHz",
            "language": spoken.language,
            "transcript": spoken.text,
            **assessment,
        }
        analysis_id = history_store.save_analysis(payload)
        return {
            "analysis_id": analysis_id,
            **payload,
        }
    except ServiceError:
        raise
    except Exception:
        log.exception("Unexpected error during analysis")
        raise ServiceError(500, "internal_error", "Unexpected server error. Check the backend terminal.")


@app.get("/history")
def list_history(
    limit: int = Query(50, ge=1, le=config.MAX_HISTORY_ITEMS),
    offset: int = Query(0, ge=0),
):
    items = history_store.list_analyses(limit=limit, offset=offset)
    total = history_store.count_analyses()
    return {
        "items": items,
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@app.get("/history/{report_id}")
def get_history_item(report_id: int):
    return history_store.get_analysis(report_id)


@app.delete("/history/{report_id}")
def delete_history_item(report_id: int):
    history_store.delete_analysis(report_id)
    return {"deleted": True, "id": report_id}


@app.get("/history/{report_id}/pdf")
def export_history_pdf(report_id: int):
    report = history_store.get_analysis(report_id)
    pdf_bytes = pdf_reporter.generate_pdf_report(report)
    headers = {
        "Content-Disposition": f'attachment; filename="truthlens-report-{report_id}.pdf"'
    }
    return Response(content=pdf_bytes, media_type="application/pdf", headers=headers)
