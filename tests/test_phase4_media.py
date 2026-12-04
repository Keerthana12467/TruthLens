"""Multi-format audio, video, WhatsApp voice-note, and security validation tests.
Run from the project root:  python -m unittest discover -s tests -t . -v
"""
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
from pathlib import Path
from unittest import mock

import config
from services import audio_processor as ap
from services import ml_classifier
from services import transcription as tr

FFMPEG = ap.find_ffmpeg()


def _make_source_wav(path: str, seconds: float = 1.0, rate: int = 44100, channels: int = 2) -> None:
    with wave.open(path, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        n = int(rate * seconds)
        frames = b"".join(
            struct.pack("<h", int(12000 * math.sin(2 * math.pi * 440 * i / rate))) * channels
            for i in range(n)
        )
        w.writeframes(frames)


class MediaContentSecurityTests(unittest.TestCase):
    def test_blocks_executable_extensions(self):
        for name in ("virus.exe", "library.dll", "script.ps1", "installer.msi", "run.bat"):
            with self.assertRaises(ap.AudioProcessingError) as cm:
                ap.validated_extension(name)
            self.assertEqual(cm.exception.status_code, 415)
            self.assertEqual(cm.exception.code, "unsupported_executable")

    def test_rejects_disguised_pe_exe_and_dll_by_content(self):
        pe_bytes = b"MZ\x90\x00\x03\x00\x00\x00" + b"\x00" * 512
        for fake_name in ("innocent.mp3", "meeting.mp4", "voice_no_ext"):
            with self.assertRaises(ap.AudioProcessingError) as cm:
                with ap.normalized_audio(io.BytesIO(pe_bytes), fake_name):
                    pass
            self.assertEqual(cm.exception.status_code, 415)
            self.assertEqual(cm.exception.code, "invalid_media_content")

    def test_rejects_disguised_elf_zip_pdf_and_scripts(self):
        samples = [
            (b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 200, "linux_bin.wav"),
            (b"PK\x03\x04\x14\x00\x00\x00" + b"\x00" * 200, "archive.mp3"),
            (b"%PDF-1.7\n1 0 obj\n" + b"x" * 200, "doc.m4a"),
            (b"#!/bin/bash\nrm -rf /\n", "shell.ogg"),
            (b"<html><body>not audio</body></html>", "page.webm"),
        ]
        for data, name in samples:
            with self.assertRaises(ap.AudioProcessingError) as cm:
                with ap.normalized_audio(io.BytesIO(data), name):
                    pass
            self.assertEqual(cm.exception.status_code, 415)
            self.assertEqual(cm.exception.code, "invalid_media_content")

    def test_allows_amr_magic_header_in_byte_validator(self):
        ap._validate_media_bytes(b"#!AMR\n\x00\x01\x02\x03")
        ap._validate_media_bytes(b"#!AMR-WB\n\x00\x01\x02\x03")


@unittest.skipUnless(FFMPEG, "FFmpeg not available")
class MultiFormatMediaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.src_wav = os.path.join(self.tmp.name, "source.wav")
        _make_source_wav(self.src_wav, seconds=1.0, rate=44100, channels=2)

    def _encode_audio(self, ext: str, args: list[str]) -> bytes:
        out = os.path.join(self.tmp.name, f"sample.{ext}")
        cmd = [FFMPEG, "-y", "-loglevel", "error", "-i", self.src_wav] + args + [out]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            self.fail(f"Failed to encode .{ext} test fixture: {proc.stderr}")
        return Path(out).read_bytes()

    def _encode_video(self, ext: str, args: list[str]) -> bytes:
        out = os.path.join(self.tmp.name, f"video.{ext}")
        cmd = [
            FFMPEG, "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=black:s=160x120:r=10:d=1.0",
            "-i", self.src_wav,
            "-shortest",
        ] + args + [out]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            self.fail(f"Failed to encode .{ext} video test fixture: {proc.stderr}")
        return Path(out).read_bytes()

    def _assert_normalized(self, data: bytes, filename: str, expected_media_type: str):
        with ap.normalized_audio(io.BytesIO(data), filename) as audio:
            with wave.open(audio.path, "rb") as w:
                self.assertEqual((w.getnchannels(), w.getframerate(), w.getsampwidth()), (1, 16000, 2))
            self.assertAlmostEqual(audio.duration_seconds, 1.0, delta=0.2)
            self.assertEqual(audio.media_type, expected_media_type)
            tmpdir = os.path.dirname(audio.path)
            self.assertTrue(os.path.isdir(tmpdir))
        self.assertFalse(os.path.exists(tmpdir), "Temporary media directory must be deleted")

    def test_audio_formats_all_supported(self):
        cases = [
            ("call.wav", Path(self.src_wav).read_bytes()),
            ("call.mp3", self._encode_audio("mp3", ["-c:a", "libmp3lame"])),
            ("call.m4a", self._encode_audio("m4a", ["-c:a", "aac"])),
            ("call.aac", self._encode_audio("aac", ["-c:a", "aac"])),
            ("call.ogg", self._encode_audio("ogg", ["-c:a", "libvorbis"])),
            ("call.opus", self._encode_audio("opus", ["-c:a", "libopus"])),
            ("call.flac", self._encode_audio("flac", ["-c:a", "flac"])),
            ("call.amr", self._encode_audio("amr", ["-ar", "8000", "-ac", "1", "-c:a", "libopencore_amrnb"])),
            ("call.wma", self._encode_audio("wma", ["-c:a", "wmav2"])),
            ("audio_only.3gp", self._encode_audio("3gp", ["-ar", "8000", "-ac", "1", "-c:a", "libopencore_amrnb"])),
        ]
        for filename, data in cases:
            with self.subTest(filename=filename):
                self._assert_normalized(data, filename, "audio")

    def test_whatsapp_opus_voice_notes(self):
        # WhatsApp PTT voice notes are typically 48 kHz mono Opus inside Ogg (.opus or .ogg)
        wa_opus = self._encode_audio("opus", ["-ar", "48000", "-ac", "1", "-c:a", "libopus", "-b:a", "24k"])
        for name in ("PTT-20261204-WA0001.opus", "WhatsApp Audio 2026-12-04.ogg", "whatsapp_voice_no_ext"):
            with self.subTest(name=name):
                self._assert_normalized(wa_opus, name, "audio")

    def test_video_formats_extract_audio_track(self):
        cases = [
            ("clip.mp4", self._encode_video("mp4", ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac"])),
            ("clip.mov", self._encode_video("mov", ["-c:v", "mpeg4", "-c:a", "aac"])),
            ("clip.mkv", self._encode_video("mkv", ["-c:v", "mpeg4", "-c:a", "libopus"])),
            ("clip.avi", self._encode_video("avi", ["-c:v", "mpeg4", "-c:a", "libmp3lame"])),
            ("clip.webm", self._encode_video("webm", ["-c:v", "libvpx", "-c:a", "libopus"])),
            ("clip.3gp", self._encode_video("3gp", ["-s", "176x144", "-c:v", "mpeg4", "-ar", "8000", "-ac", "1", "-c:a", "libopencore_amrnb"])),
        ]
        for filename, data in cases:
            with self.subTest(filename=filename):
                self._assert_normalized(data, filename, "video")

    def test_silent_video_without_audio_track_rejected(self):
        silent_mp4 = os.path.join(self.tmp.name, "silent.mp4")
        subprocess.run(
            [
                FFMPEG, "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=160x120:r=10:d=1.0",
                "-c:v", "libx264", "-an", silent_mp4,
            ],
            check=True,
        )
        with self.assertRaises(ap.AudioProcessingError) as cm:
            self._assert_normalized(Path(silent_mp4).read_bytes(), "silent.mp4", "video")
        self.assertEqual(cm.exception.status_code, 422)
        self.assertEqual(cm.exception.code, "no_audio_stream")

    def test_corrupt_empty_and_unsupported_media(self):
        with self.assertRaises(ap.AudioProcessingError) as cm_empty:
            self._assert_normalized(b"", "empty.opus", "audio")
        self.assertEqual(cm_empty.exception.status_code, 400)

        with self.assertRaises(ap.AudioProcessingError) as cm_corrupt:
            self._assert_normalized(os.urandom(4096), "corrupt.mp4", "video")
        self.assertEqual(cm_corrupt.exception.status_code, 415)

        with self.assertRaises(ap.AudioProcessingError) as cm_ext:
            self._assert_normalized(b"plain text", "notes.txt", "audio")
        self.assertEqual(cm_ext.exception.status_code, 415)
        self.assertEqual(cm_ext.exception.code, "unsupported_extension")


try:
    from fastapi.testclient import TestClient
    import backend
    HAVE_API = True
except Exception:
    HAVE_API = False


@unittest.skipUnless(HAVE_API and FFMPEG, "fastapi, httpx and FFmpeg are required")
class MultiFormatApiTests(unittest.TestCase):
    def setUp(self):
        tr._model = None
        ml_classifier.reset_cached_model()
        self.addCleanup(setattr, tr, "_model", None)
        self.addCleanup(ml_classifier.reset_cached_model)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = os.path.join(self.tmp.name, "media_api.db")
        p_db = mock.patch.object(config, "HISTORY_DB_PATH", self.db_path)
        p_db.start()
        self.addCleanup(p_db.stop)

        self.src_wav = os.path.join(self.tmp.name, "src.wav")
        _make_source_wav(self.src_wav, seconds=1.0)

    def _fake_whisper(self, text):
        mod = types.ModuleType("whisper")
        class Fake:
            def transcribe(self, audio, **kw):
                return {"text": text, "language": "en"}
        mod.load_model = lambda name: Fake()
        return mod

    def test_analyze_whatsapp_opus_and_video_mp4_preserve_all_features(self):
        wa_opus = os.path.join(self.tmp.name, "PTT-20261204-WA0001.opus")
        subprocess.run(
            [FFMPEG, "-y", "-loglevel", "error", "-i", self.src_wav, "-ar", "48000", "-ac", "1", "-c:a", "libopus", wa_opus],
            check=True,
        )
        mp4_path = os.path.join(self.tmp.name, "call_video.mp4")
        subprocess.run(
            [
                FFMPEG, "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=160x120:r=10:d=1.0",
                "-i", self.src_wav, "-shortest",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", mp4_path,
            ],
            check=True,
        )

        scam_text = "I am calling from your bank. Share your OTP immediately or your account will be blocked."
        with mock.patch.dict(sys.modules, {"whisper": self._fake_whisper(scam_text)}):
            with TestClient(backend.app) as c:
                health = c.get("/health").json()
                self.assertTrue(health["ffprobe_available"])
                for fmt in ("opus", "mp4", "mov", "mkv", "avi", "webm", "amr", "wma", "3gp"):
                    self.assertIn(fmt, health["supported_formats"])

                r_opus = c.post(
                    "/analyze",
                    files={"file": ("PTT-20261204-WA0001.opus", Path(wa_opus).read_bytes(), "audio/ogg")},
                )
                self.assertEqual(r_opus.status_code, 200)
                body_opus = r_opus.json()
                self.assertEqual(body_opus["media_type"], "audio")
                self.assertEqual(body_opus["risk_level"], "HIGH")
                self.assertIn("analysis_id", body_opus)

                r_mp4 = c.post(
                    "/analyze",
                    files={"file": ("call_video.mp4", Path(mp4_path).read_bytes(), "video/mp4")},
                )
                self.assertEqual(r_mp4.status_code, 200)
                body_mp4 = r_mp4.json()
                self.assertEqual(body_mp4["media_type"], "video")
                self.assertEqual(body_mp4["converted_to"], "WAV, mono, 16 kHz")
                self.assertEqual(body_mp4["risk_level"], "HIGH")

                # Verify history & PDF export work for video upload too
                rid = body_mp4["analysis_id"]
                pdf_res = c.get(f"/history/{rid}/pdf")
                self.assertEqual(pdf_res.status_code, 200)
                self.assertTrue(pdf_res.content.startswith(b"%PDF-"))

                # Verify disguised EXE uploaded as .mp3 is rejected
                pe_res = c.post(
                    "/analyze",
                    files={"file": ("disguised.mp3", b"MZ\x90\x00" + b"\x00" * 300, "audio/mpeg")},
                )
                self.assertEqual(pe_res.status_code, 415)
                self.assertIsInstance(pe_res.json()["detail"], str)


if __name__ == "__main__":
    unittest.main()
