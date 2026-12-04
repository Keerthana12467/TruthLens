
"""Whisper speech-to-text. The model is loaded once and reused for every request."""
import logging
import threading
import wave
from dataclasses import dataclass
from typing import Optional

import config
from services.errors import ServiceError

log = logging.getLogger("truthlens.transcription")

# A segment is treated as "not speech" when Whisper is both unsure there is speech
# and unconfident in its text.
NO_SPEECH_PROB = 0.6
LOW_AVG_LOGPROB = -1.0

_model = None
_load_lock = threading.Lock()
_infer_lock = threading.Lock()


class TranscriptionError(ServiceError):
    pass


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    language: Optional[str]


def is_model_loaded() -> bool:
    return _model is not None


def load_model():
    """Load the model once. Safe to call repeatedly and from several threads."""
    global _model

    with _load_lock:
        if _model is not None:
            return _model

        try:
            import whisper
        except ImportError:
            log.error("openai-whisper is not installed.")
            raise TranscriptionError(
                503,
                "whisper_not_installed",
                "Speech recognition is not installed on the server."
            )

        try:
            log.info(
                "Loading Whisper model '%s' (first run may download it)...",
                config.WHISPER_MODEL
            )
            _model = whisper.load_model(config.WHISPER_MODEL)

        except Exception:
            log.exception("Whisper model failed to load")
            raise TranscriptionError(
                503,
                "model_load_failed",
                "The speech recognition model could not be loaded. "
                "Check the backend terminal."
            )

        log.info("Whisper model ready.")
        return _model


def _load_samples(wav_path: str):
    """Read normalized WAV directly so Whisper never needs ffmpeg on PATH."""
    import numpy as np

    with wave.open(wav_path, "rb") as w:
        if (
            w.getframerate(),
            w.getnchannels(),
            w.getsampwidth()
        ) != (16000, 1, 2):
            raise TranscriptionError(
                500,
                "bad_audio_format",
                "Internal audio format error."
            )

        frames = w.readframes(w.getnframes())

    return (
        np.frombuffer(frames, dtype=np.int16)
        .astype(np.float32) / 32768.0
    )


def _has_speech(segments) -> bool:
    return any(
        not (
            s.get("no_speech_prob", 0.0) > NO_SPEECH_PROB
            and s.get("avg_logprob", 0.0) < LOW_AVG_LOGPROB
        )
        for s in segments
    )


def transcribe(wav_path: str) -> TranscriptionResult:
    model = load_model()

    try:
        samples = _load_samples(wav_path)

        # Whisper requires None for automatic language detection.
        # Passing the string "auto" causes:
        # ValueError: Unsupported language: auto
        language_setting = config.WHISPER_LANGUAGE

        if (
            language_setting is None
            or str(language_setting).strip().lower() == "auto"
        ):
            language_setting = None

        # Context hint for Kannada-English mixed conversations.
        bilingual_prompt = (
            "A natural conversation between Indian speakers. "
            "The speakers may switch between Kannada and English "
            "within the same sentence. Recognize both languages. "
            "Preserve Kannada words in Kannada script and English "
            "words in English. Do not translate. "
            "The conversation may contain UPI, OTP, PIN, KYC, "
            "Aadhaar, bank account, transaction, rupees, "
            "password and verification terminology."
        )

        with _infer_lock:
            result = model.transcribe(
                samples,
                fp16=False,
                language=language_setting,
                task="transcribe",
                beam_size=5,
                temperature=0,
                condition_on_previous_text=True,
                initial_prompt=bilingual_prompt
            )

    except ServiceError:
        raise

    except Exception:
        log.exception("Whisper transcription failed")
        raise TranscriptionError(
            500,
            "transcription_failed",
            "Speech transcription failed. Check the backend terminal."
        )

    text = (result.get("text") or "").strip()
    segments = result.get("segments")

    if not text or (segments and not _has_speech(segments)):
        raise TranscriptionError(
            422,
            "no_speech",
            "No clear speech was detected in this recording. "
            "Try a clearer or louder recording."
        )

    return TranscriptionResult(
        text=text,
        language=result.get("language")
    )
