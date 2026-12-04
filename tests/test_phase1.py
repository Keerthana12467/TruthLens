"""Phase 1 tests. Run from the project root:  python -m unittest discover -s tests -t . -v
Needs FFmpeg (PATH or FFMPEG_PATH). API tests are skipped if fastapi/httpx are missing."""
import io
import math
import os
import struct
import subprocess
import sys
import tempfile
import types
import unittest
import wave
from unittest import mock

import numpy  # noqa: F401  (import before sys.modules is patched in tests)

import config
from services import audio_processor as ap
from services import transcription as tr

FFMPEG = ap.find_ffmpeg()


def make_wav(path, seconds=1.0, rate=44100, channels=2, freq=440):
    with wave.open(path, "wb") as w:
        w.setnchannels(channels); w.setsampwidth(2); w.setframerate(rate)
        n = int(rate * seconds)
        frames = b"".join(
            struct.pack("<h", int(12000 * math.sin(2 * math.pi * freq * i / rate))) * channels
            for i in range(n))
        w.writeframes(frames)


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


class NameAndExtensionTests(unittest.TestCase):
    def test_sanitize(self):
        self.assertEqual(ap.sanitize_display_name("../../etc/passwd"), "passwd")
        self.assertEqual(ap.sanitize_display_name(r"C:\Users\x\call.mp3"), "call.mp3")
        self.assertEqual(ap.sanitize_display_name("a\x00b\x1f.wav"), "ab.wav")
        self.assertEqual(ap.sanitize_display_name(""), "recording")
        self.assertEqual(ap.sanitize_display_name(None), "recording")
        self.assertEqual(ap.sanitize_display_name(".."), "recording")
        self.assertLessEqual(len(ap.sanitize_display_name("x" * 500 + ".wav")), 120)

    def test_extension(self):
        self.assertEqual(ap.validated_extension("call.MP3"), "mp3")
        self.assertEqual(ap.validated_extension("noextension"), "")
        with self.assertRaises(ap.AudioProcessingError) as cm:
            ap.validated_extension("virus.exe")
        self.assertEqual(cm.exception.status_code, 415)


@unittest.skipUnless(FFMPEG, "FFmpeg not available")
class AudioPipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def wav_file(self, **kw):
        p = os.path.join(self.tmp.name, "src.wav")
        make_wav(p, **kw)
        return p

    def run_pipeline(self, data, name):
        with ap.normalized_audio(io.BytesIO(data), name) as a:
            with wave.open(a.path, "rb") as w:
                info = (w.getnchannels(), w.getframerate(), w.getsampwidth())
            return a, info, os.path.dirname(a.path)

    def test_wav_normalized_and_temp_removed(self):
        a, info, tmpdir = self.run_pipeline(read_bytes(self.wav_file(seconds=1.0)), "call.wav")
        self.assertEqual(info, (1, 16000, 2))
        self.assertAlmostEqual(a.duration_seconds, 1.0, delta=0.1)
        self.assertFalse(os.path.exists(tmpdir), "temp directory must be cleaned up")

    def test_temp_removed_when_body_raises(self):
        data = read_bytes(self.wav_file())
        holder = {}
        with self.assertRaises(RuntimeError):
            with ap.normalized_audio(io.BytesIO(data), "x.wav") as a:
                holder["dir"] = os.path.dirname(a.path)
                raise RuntimeError("boom")
        self.assertFalse(os.path.exists(holder["dir"]))

    def _encoded(self, fmt_args, ext):
        out = os.path.join(self.tmp.name, "enc." + ext)
        r = subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", self.wav_file()] + fmt_args + [out],
                           capture_output=True)
        if r.returncode != 0:
            self.skipTest("this FFmpeg build cannot encode ." + ext)
        return read_bytes(out)

    def test_mp3(self):
        a, info, _ = self.run_pipeline(self._encoded(["-c:a", "libmp3lame"], "mp3"), "call.mp3")
        self.assertEqual(info, (1, 16000, 2))

    def test_m4a(self):
        a, info, _ = self.run_pipeline(self._encoded(["-c:a", "aac"], "m4a"), "call.m4a")
        self.assertEqual(info, (1, 16000, 2))

    def test_ogg(self):
        a, info, _ = self.run_pipeline(self._encoded(["-c:a", "libvorbis"], "ogg"), "call.ogg")
        self.assertEqual(info, (1, 16000, 2))

    def test_traversal_filename_is_harmless(self):
        a, info, _ = self.run_pipeline(read_bytes(self.wav_file()), "../../evil.wav")
        self.assertEqual(a.display_name, "evil.wav")

    def test_corrupt_audio(self):
        with self.assertRaises(ap.AudioProcessingError) as cm:
            self.run_pipeline(os.urandom(5000), "bad.wav")
        self.assertEqual(cm.exception.status_code, 415)
        self.assertNotIn("/tmp", cm.exception.message)

    def test_empty_upload(self):
        with self.assertRaises(ap.AudioProcessingError) as cm:
            self.run_pipeline(b"", "empty.wav")
        self.assertEqual(cm.exception.status_code, 400)

    def test_oversize_upload(self):
        with mock.patch.object(config, "MAX_UPLOAD_MB", 1):
            with self.assertRaises(ap.AudioProcessingError) as cm:
                self.run_pipeline(b"\0" * (1024 * 1024 + 1), "big.wav")
        self.assertEqual(cm.exception.status_code, 413)

    def test_too_short(self):
        with self.assertRaises(ap.AudioProcessingError) as cm:
            self.run_pipeline(read_bytes(self.wav_file(seconds=0.1)), "short.wav")
        self.assertEqual(cm.exception.status_code, 422)

    def test_too_long(self):
        data = read_bytes(self.wav_file(seconds=5, rate=8000, channels=1))
        with mock.patch.object(config, "MAX_AUDIO_SECONDS", 2):
            with self.assertRaises(ap.AudioProcessingError) as cm:
                self.run_pipeline(data, "long.wav")
        self.assertEqual(cm.exception.status_code, 413)

    def test_unsupported_extension_rejected_before_processing(self):
        with self.assertRaises(ap.AudioProcessingError) as cm:
            self.run_pipeline(b"data", "malware.exe")
        self.assertEqual(cm.exception.status_code, 415)

    def test_ffmpeg_missing(self):
        with mock.patch.object(config, "FFMPEG_PATH", None), \
             mock.patch.object(ap.shutil, "which", return_value=None), \
             mock.patch.object(ap, "_auto_detect_ffmpeg", return_value=None):
            with self.assertRaises(ap.AudioProcessingError) as cm:
                self.run_pipeline(b"data", "a.wav")
        self.assertEqual(cm.exception.code, "ffmpeg_not_found")

    def test_ffmpeg_auto_detect_fallback(self):
        with mock.patch.object(config, "FFMPEG_PATH", None), \
             mock.patch.object(ap.shutil, "which", return_value=None), \
             mock.patch.object(ap, "_auto_detect_ffmpeg", return_value=FFMPEG):
            self.assertEqual(ap.find_ffmpeg(), FFMPEG)

    def test_ffmpeg_path_file_and_folder(self):
        with mock.patch.object(config, "FFMPEG_PATH", FFMPEG):
            self.assertEqual(ap.find_ffmpeg(), FFMPEG)
        with mock.patch.object(config, "FFMPEG_PATH", os.path.dirname(FFMPEG)):
            self.assertTrue(ap.find_ffmpeg().endswith(os.path.basename(FFMPEG)))
        with mock.patch.object(config, "FFMPEG_PATH", "/nonexistent/dir"), \
             mock.patch.object(ap.shutil, "which", return_value=None), \
             mock.patch.object(ap, "_auto_detect_ffmpeg", return_value=None):
            self.assertIsNone(ap.find_ffmpeg())


class FakeModel:
    def __init__(self, result): self.result, self.calls = result, []
    def transcribe(self, audio, **kw):
        self.calls.append((len(audio), kw)); return self.result


def fake_whisper(result, counter):
    mod = types.ModuleType("whisper")
    def load_model(name):
        counter.append(name); return FakeModel(result)
    mod.load_model = load_model
    return mod


class TranscriptionTests(unittest.TestCase):
    def setUp(self):
        tr._model = None
        self.addCleanup(setattr, tr, "_model", None)
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.wav = os.path.join(self.tmp.name, "n.wav")
        make_wav(self.wav, seconds=1, rate=16000, channels=1)

    def run_with(self, result, counter=None):
        counter = counter if counter is not None else []
        with mock.patch.dict(sys.modules, {"whisper": fake_whisper(result, counter)}):
            return tr.transcribe(self.wav), counter

    def test_text_and_language(self):
        res, _ = self.run_with({"text": " Hello there ", "language": "en",
                                "segments": [{"no_speech_prob": 0.01, "avg_logprob": -0.2}]})
        self.assertEqual((res.text, res.language), ("Hello there", "en"))

    def test_model_loaded_once(self):
        counter = []
        with mock.patch.dict(sys.modules, {"whisper": fake_whisper({"text": "hi", "language": "en"}, counter)}):
            tr.transcribe(self.wav); tr.transcribe(self.wav); tr.transcribe(self.wav)
        self.assertEqual(counter, [config.WHISPER_MODEL])

    def test_samples_are_float32_array_and_autodetect(self):
        counter = []
        with mock.patch.dict(sys.modules, {"whisper": fake_whisper({"text": "hi", "language": "en"}, counter)}):
            tr.transcribe(self.wav)
        length, kw = tr._model.calls[0]
        self.assertEqual(length, 16000)
        self.assertIsNone(kw["language"]); self.assertIs(kw["fp16"], False)

    def test_forced_language(self):
        with mock.patch.object(config, "WHISPER_LANGUAGE", "hi"):
            self.run_with({"text": "x", "language": "hi"})
            self.assertEqual(tr._model.calls[0][1]["language"], "hi")

    def test_empty_text(self):
        with self.assertRaises(tr.TranscriptionError) as cm:
            self.run_with({"text": "  ", "language": "en", "segments": []})
        self.assertEqual((cm.exception.status_code, cm.exception.code), (422, "no_speech"))

    def test_hallucinated_silence(self):
        with self.assertRaises(tr.TranscriptionError) as cm:
            self.run_with({"text": "Thank you.", "language": "en",
                           "segments": [{"no_speech_prob": 0.9, "avg_logprob": -1.8}]})
        self.assertEqual(cm.exception.code, "no_speech")

    def test_load_failure(self):
        mod = types.ModuleType("whisper")
        def boom(name): raise RuntimeError("secret /internal/path")
        mod.load_model = boom
        with mock.patch.dict(sys.modules, {"whisper": mod}):
            with self.assertRaises(tr.TranscriptionError) as cm:
                tr.transcribe(self.wav)
        self.assertEqual(cm.exception.status_code, 503)
        self.assertNotIn("secret", cm.exception.message)
        self.assertFalse(tr.is_model_loaded())

    def test_whisper_not_installed(self):
        with mock.patch.dict(sys.modules, {"whisper": None}):
            with self.assertRaises(tr.TranscriptionError) as cm:
                tr.transcribe(self.wav)
        self.assertEqual(cm.exception.code, "whisper_not_installed")

    def test_inference_error_is_hidden(self):
        mod = types.ModuleType("whisper")
        class Bad:
            def transcribe(self, *a, **k): raise ValueError("internal detail")
        mod.load_model = lambda n: Bad()
        with mock.patch.dict(sys.modules, {"whisper": mod}):
            with self.assertRaises(tr.TranscriptionError) as cm:
                tr.transcribe(self.wav)
        self.assertNotIn("internal", cm.exception.message)


try:
    from fastapi.testclient import TestClient
    import backend
    HAVE_API = True
except Exception:  # fastapi / httpx not installed
    HAVE_API = False


@unittest.skipUnless(HAVE_API and FFMPEG, "fastapi, httpx and FFmpeg are required")
class ApiTests(unittest.TestCase):
    """Uses a fake Whisper so no model download is needed."""
    def setUp(self):
        tr._model = None
        self.addCleanup(setattr, tr, "_model", None)
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        p_db = mock.patch.object(config, "HISTORY_DB_PATH", os.path.join(self.tmp.name, "p1_history.db"))
        p_db.start(); self.addCleanup(p_db.stop)
        self.wav = os.path.join(self.tmp.name, "c.wav"); make_wav(self.wav)
        text = "I am calling from your bank. Share your OTP immediately."
        p = mock.patch.dict(sys.modules, {"whisper": fake_whisper({"text": text, "language": "en"}, [])})
        p.start(); self.addCleanup(p.stop)

    def test_health(self):
        with TestClient(backend.app) as c:
            r = c.get("/health").json()
        self.assertEqual(r["status"], "ok"); self.assertTrue(r["model_loaded"])

    def test_analyze_contract(self):
        with TestClient(backend.app) as c:
            r = c.post("/analyze", files={"file": ("call.wav", read_bytes(self.wav), "audio/wav")})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        for key in ("filename", "converted_to", "language", "transcript", "risk_score",
                    "risk_level", "summary", "flags", "advice"):
            self.assertIn(key, body)
        self.assertEqual(body["language"], "en")

    def test_errors_use_detail_string(self):
        with TestClient(backend.app) as c:
            missing = c.post("/analyze")
            bad = c.post("/analyze", files={"file": ("bad.wav", os.urandom(3000), "audio/wav")})
        for r in (missing, bad):
            self.assertIsInstance(r.json()["detail"], str)
        self.assertEqual(bad.status_code, 415)

    def test_cors_for_live_server(self):
        with TestClient(backend.app) as c:
            r = c.options("/analyze", headers={"Origin": "http://127.0.0.1:5500",
                                               "Access-Control-Request-Method": "POST"})
            evil = c.options("/analyze", headers={"Origin": "http://evil.example",
                                                  "Access-Control-Request-Method": "POST"})
        self.assertEqual(r.headers.get("access-control-allow-origin"), "http://127.0.0.1:5500")
        self.assertNotEqual(evil.headers.get("access-control-allow-origin"), "http://evil.example")


if __name__ == "__main__":
    unittest.main()
