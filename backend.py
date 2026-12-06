
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import assemblyai as aai
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool


app = FastAPI(
    title="TruthLens Audio Analysis API",
    version="2.3"
)


# -------------------------------
# CORS CONFIGURATION
# -------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://voice-transcript-analyzer.vercel.app",
        "https://truth-lens-ten-beryl.vercel.app",
        "http://127.0.0.1:5500",
        "http://localhost:5500",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------------------------------
# CONFIGURATION
# -------------------------------

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "100"))

ASSEMBLYAI_API_KEY = os.getenv("ASSEMBLYAI_API_KEY", "").strip()


# -------------------------------
# FFMPEG CONFIGURATION
# -------------------------------

def get_ffmpeg():
    exe = shutil.which("ffmpeg")

    if exe:
        return exe

    raise RuntimeError(
        "FFmpeg not found. Install FFmpeg on the backend server."
    )


# -------------------------------
# ASSEMBLYAI TRANSCRIPTION
# -------------------------------

def transcribe_audio(audio_path: str):
    if not ASSEMBLYAI_API_KEY:
        raise RuntimeError(
            "AssemblyAI API key is not configured. "
            "Set ASSEMBLYAI_API_KEY in Railway variables."
        )

    aai.settings.api_key = ASSEMBLYAI_API_KEY

    config = aai.TranscriptionConfig(
        speech_models=["universal-2"],
        language_detection=True,
    )

    transcriber = aai.Transcriber()

    transcript = transcriber.transcribe(
        audio_path,
        config=config
    )

    if transcript.status == aai.TranscriptStatus.error:
        raise RuntimeError(
            transcript.error or "AssemblyAI transcription failed."
        )

    text = (transcript.text or "").strip()

    if not text:
        raise ValueError(
            "No speech could be detected in this recording."
        )

    response_data = transcript.json_response or {}

    return {
        "text": text,
        "language": response_data.get("language_code"),
    }


# -------------------------------
# SCAM WARNING PATTERNS
# -------------------------------

PATTERNS = {
    "Urgency or pressure": [
        "immediately",
        "right now",
        "urgent",
        "within 24 hours",
        "act now",
        "last chance",
        "within a minute",
        "today only"
    ],

    "Threat or intimidation": [
        "account will be blocked",
        "account will be suspended",
        "you will be arrested",
        "police are coming",
        "permanently closed",
        "legal action",
        "you will be jailed"
    ],

    "Credential or payment request": [
        "share your otp",
        "tell me your otp",
        "otp",
        "password",
        "banking pin",
        "upi pin",
        "send money",
        "transfer money",
        "pay now",
        "card number"
    ],

    "Suspicious link or verification request": [
        "click this link",
        "verify your account",
        "update your kyc",
        "confirm your details",
        "open this link"
    ],

    "Impersonation cue": [
        "i am calling from your bank",
        "from the police department",
        "from customer support",
        "your account has been compromised"
    ],
}


# -------------------------------
# TRANSCRIPT ANALYSIS
# -------------------------------

def assess_transcript(transcript: str):

    text = transcript.lower()
    found = []

    for category, phrases in PATTERNS.items():

        matches = [
            phrase for phrase in phrases
            if phrase in text
        ]

        if matches:
            found.append({
                "category": category,
                "matches": matches
            })

    score = min(
        100,
        sum(
            min(2, len(item["matches"])) * 14
            for item in found
        )
    )

    if score >= 56:
        level = "HIGH"
        summary = (
            "Several warning patterns were detected. "
            "Verify independently before taking action."
        )

    elif score >= 28:
        level = "MODERATE"
        summary = (
            "Some suspicious language cues were detected. "
            "Review the highlighted phrases and verify the caller."
        )

    else:
        level = "LOW"
        summary = (
            "Few or no configured warning phrases were found. "
            "This does not guarantee that the call is safe."
        )

    flags = []

    for item in found:
        flags.append(
            item["category"] + ": " +
            ", ".join(item["matches"])
        )

    advice = (
        "Never share OTPs, passwords, PINs or banking "
        "credentials. Do not transfer money under pressure. "
        "Verify the caller independently using an official "
        "contact number."
    )

    return {
        "risk_score": score,
        "risk_level": level,
        "summary": summary,
        "flags": flags,
        "advice": advice,
        "matched_patterns": found
    }


# -------------------------------
# HEALTH CHECK
# -------------------------------

@app.get("/health")
def health():

    return {
        "status": "ok",
        "service": "TruthLens Audio Analysis API",
        "transcription_provider": "AssemblyAI",
        "assemblyai_configured": bool(ASSEMBLYAI_API_KEY),
        "language_mode": "automatic"
    }


# -------------------------------
# AUDIO ANALYSIS API
# -------------------------------

@app.post("/analyze")
async def analyze_audio(file: UploadFile = File(...)):

    raw = await file.read()

    if not raw:
        raise HTTPException(
            status_code=400,
            detail="Uploaded audio file is empty."
        )

    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"Maximum upload size is {MAX_UPLOAD_MB} MB."
        )

    safe_name = Path(
        file.filename or "recording"
    ).name

    try:
        ffmpeg = get_ffmpeg()

    except RuntimeError as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )

    with tempfile.TemporaryDirectory(
        prefix="truthlens_"
    ) as temp_dir:

        source = os.path.join(temp_dir, safe_name)

        normalized = os.path.join(
            temp_dir,
            "normalized.wav"
        )

        with open(source, "wb") as f:
            f.write(raw)

        # Normalize audio to mono, 16 kHz WAV.
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel", "error",
            "-y",
            "-i", source,
            "-vn",
            "-af", "loudnorm=I=-20:TP=-2:LRA=11",
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "pcm_s16le",
            normalized
        ]

        try:
            conversion = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=180
            )

        except subprocess.TimeoutExpired:
            raise HTTPException(
                status_code=408,
                detail="Audio conversion timed out."
            )

        if (
            conversion.returncode != 0
            or not os.path.isfile(normalized)
        ):
            detail = (
                conversion.stderr
                or "FFmpeg could not decode this audio."
            ).strip()

            raise HTTPException(
                status_code=415,
                detail="Audio conversion failed: " + detail[-500:]
            )

        # Send normalized audio to AssemblyAI.
        try:
            transcription = await run_in_threadpool(
                transcribe_audio,
                normalized
            )

        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=str(exc)
            )

        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Transcription failed: {exc}"
            )

        transcript = transcription["text"]
        language = transcription["language"]

        # Analyze transcript using existing risk engine.
        assessment = assess_transcript(transcript)

        return {
            "filename": safe_name,
            "converted_to": "WAV, mono, 16 kHz, normalized",
            "language": language,
            "transcript": transcript,
            **assessment,
            "transcription_provider": "AssemblyAI",
            "disclaimer": (
                "Academic prototype using keyword-based "
                "heuristics. Risk score is not a validated "
                "fraud probability."
            )
        }


# -------------------------------
# ROOT ENDPOINT
# -------------------------------

@app.get("/")
def root():

    return {
        "service": "TruthLens Audio Analysis API",
        "version": "2.3",
        "status": "ok",
        "transcription_provider": "AssemblyAI",
        "health": "/health",
        "docs": "/docs"
    }
