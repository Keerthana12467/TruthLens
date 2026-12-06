
"""AssemblyAI speech-to-text service for TruthLens."""

import logging
import os
from dataclasses import dataclass
from typing import Optional

import assemblyai as aai
import config

from services.errors import ServiceError

log = logging.getLogger("truthlens.transcription")


class TranscriptionError(ServiceError):
    pass


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    language: Optional[str]


def load_model():
    """
    Compatibility with the existing backend startup.
    AssemblyAI uses a hosted model, so no local model is loaded.
    """
    api_key = os.getenv("ASSEMBLYAI_API_KEY", "").strip()

    if not api_key:
        log.error("ASSEMBLYAI_API_KEY is missing.")
        raise TranscriptionError(
            503,
            "transcription_not_configured",
            "AssemblyAI API key is not configured."
        )

    aai.settings.api_key = api_key

    log.info("AssemblyAI transcription service initialized.")
    return None


def is_model_loaded() -> bool:
    """Check whether AssemblyAI is configured."""
    return bool(os.getenv("ASSEMBLYAI_API_KEY", "").strip())


def transcribe(wav_path: str) -> TranscriptionResult:
    """Transcribe a normalized audio file using AssemblyAI."""

    api_key = os.getenv("ASSEMBLYAI_API_KEY", "").strip()

    if not api_key:
        raise TranscriptionError(
            503,
            "transcription_not_configured",
            "AssemblyAI API key is not configured."
        )

    if not os.path.isfile(wav_path):
        raise TranscriptionError(
            400,
            "audio_file_missing",
            "The audio file could not be found."
        )

    try:
        aai.settings.api_key = api_key

        transcription_config = aai.TranscriptionConfig(
            speech_models=["universal-2"],
            language_detection=True,
        )

        log.info("Sending audio to AssemblyAI for transcription.")

        transcript = aai.Transcriber().transcribe(
            wav_path,
            config=transcription_config
        )

        if transcript.status == aai.TranscriptStatus.error:
            log.error(
                "AssemblyAI transcription error: %s",
                transcript.error
            )
            raise TranscriptionError(
                502,
                "transcription_failed",
                "The audio transcription service could not process this recording."
            )

        text = (transcript.text or "").strip()

        if not text:
            raise TranscriptionError(
                422,
                "no_speech",
                "No clear speech was detected in this recording. "
                "Try a clearer or louder recording."
            )

        language = getattr(transcript, "language_code", None)

        log.info("AssemblyAI transcription completed successfully.")

        return TranscriptionResult(
            text=text,
            language=language
        )

    except ServiceError:
        raise

    except Exception:
        log.exception("AssemblyAI transcription request failed")

        raise TranscriptionError(
            502,
            "transcription_service_error",
            "Speech transcription failed. Check the backend terminal."
        )
