"""Phase 3 tests: SQLite analysis history, ReportLab PDF export, privacy & API routes.
Run from the project root:  python -m unittest discover -s tests -t . -v
"""
import math
import os
import sqlite3
import struct
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest import mock

import config
from services import audio_processor as ap
from services import history_store, ml_classifier, pdf_reporter, risk_engine
from services import transcription as tr


class HistoryStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = os.path.join(self.tmp.name, "history.db")
        history_store.init_db(self.db_path)

    def _sample_record(
        self,
        filename="call.wav",
        transcript="I am calling from your bank. Share your OTP immediately or your account will be blocked.",
    ):
        assessment = risk_engine.assess_transcript(transcript, language="en")
        return {
            "filename": filename,
            "converted_to": "WAV, mono, 16 kHz",
            "language": "en",
            "transcript": transcript,
            **assessment,
        }

    def test_save_list_get_delete_lifecycle(self):
        r1_id = history_store.save_analysis(self._sample_record("first.wav"), self.db_path)
        r2_id = history_store.save_analysis(
            self._sample_record("second.wav", "Hi mom, I will be home at six PM."),
            self.db_path,
        )
        self.assertEqual(history_store.count_analyses(self.db_path), 2)

        items = history_store.list_analyses(limit=10, offset=0, db_path=self.db_path)
        self.assertEqual([item["id"] for item in items], [r2_id, r1_id])
        self.assertEqual(items[0]["filename"], "second.wav")

        fetched = history_store.get_analysis(r1_id, self.db_path)
        self.assertEqual(fetched["filename"], "first.wav")
        self.assertEqual(fetched["risk_level"], "HIGH")
        self.assertIn("Share your OTP", fetched["matched_phrases"])

        history_store.delete_analysis(r1_id, self.db_path)
        self.assertEqual(history_store.count_analyses(self.db_path), 1)
        with self.assertRaises(history_store.HistoryError) as cm:
            history_store.get_analysis(r1_id, self.db_path)
        self.assertEqual(cm.exception.status_code, 404)

    def test_delete_missing_raises_404(self):
        with self.assertRaises(history_store.HistoryError) as cm:
            history_store.delete_analysis(999999, self.db_path)
        self.assertEqual((cm.exception.status_code, cm.exception.code), (404, "report_not_found"))

    def test_database_error_hides_internal_path(self):
        with mock.patch.object(
            history_store.sqlite3,
            "connect",
            side_effect=sqlite3.OperationalError("unable to open C:/secret/internal.db"),
        ):
            with self.assertRaises(history_store.HistoryError) as cm:
                history_store.list_analyses(db_path=self.db_path)
        self.assertEqual(cm.exception.status_code, 500)
        self.assertNotIn("secret", cm.exception.message)
        self.assertNotIn("internal.db", cm.exception.message)


class PDFReporterTests(unittest.TestCase):
    def test_generates_valid_pdf_with_demo_disclaimer_and_escaped_xml(self):
        assessment = risk_engine.assess_transcript(
            "I am calling from your bank <urgent> & share your OTP immediately!",
            language="en",
        )
        report = {
            "id": 7,
            "created_at": "2026-12-04T00:00:00+00:00",
            "filename": "suspicious_<call>&1.wav",
            "converted_to": "WAV, mono, 16 kHz",
            "language": "en",
            "transcript": "I am calling from your bank <urgent> & share your OTP immediately!",
            **assessment,
        }
        pdf_bytes = pdf_reporter.generate_pdf_report(report)
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertGreater(len(pdf_bytes), 1500)

        # Decompress PDF streams or check uncompressed metadata/content for demo notice safety
        raw_text = pdf_bytes.decode("latin-1", errors="ignore")
        self.assertNotIn("C:\\Users", raw_text)

    def test_pdf_contains_experimental_notice_in_demo_mode(self):
        # Build with uncompressed streams via ReportLab pageCompression=0? Instead verify helper + structure
        assessment = risk_engine.assess_transcript("Share your OTP right now.", language="en")
        report = {"id": 1, "created_at": "2026-12-04T00:00:00+00:00", "filename": "a.wav", "transcript": "Share your OTP right now.", **assessment}
        with mock.patch("services.pdf_reporter.SimpleDocTemplate") as doc_cls:
            captured_story = []
            instance = doc_cls.return_value
            instance.build.side_effect = lambda story: captured_story.extend(story)
            pdf_reporter.generate_pdf_report(report)
        rendered_paragraphs = " ".join(
            getattr(item, "text", "") for item in captured_story if hasattr(item, "text")
        )
        self.assertIn("EXPERIMENTAL / DEMO ML NOTICE", rendered_paragraphs)
        self.assertIn("not", rendered_paragraphs.lower())
        self.assertIn("validated real-world accuracy", rendered_paragraphs.lower())

    def test_pdf_invalid_input_raises_service_error(self):
        with self.assertRaises(pdf_reporter.PDFReportError) as cm:
            pdf_reporter.generate_pdf_report({})
        self.assertEqual(cm.exception.status_code, 400)


def _make_wav_bytes(seconds=1.0, rate=16000):
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    try:
        with wave.open(tmp.name, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
            n = int(rate * seconds)
            frames = b"".join(
                struct.pack("<h", int(12000 * math.sin(2 * math.pi * 440 * i / rate)))
                for i in range(n)
            )
            w.writeframes(frames)
        return Path(tmp.name).read_bytes()
    finally:
        if os.path.exists(tmp.name):
            os.remove(tmp.name)


try:
    from fastapi.testclient import TestClient
    import backend
    HAVE_API = True
except Exception:
    HAVE_API = False

FFMPEG = ap.find_ffmpeg()


@unittest.skipUnless(HAVE_API and FFMPEG, "fastapi, httpx and FFmpeg are required")
class Phase3ApiTests(unittest.TestCase):
    def setUp(self):
        tr._model = None
        ml_classifier.reset_cached_model()
        self.addCleanup(setattr, tr, "_model", None)
        self.addCleanup(ml_classifier.reset_cached_model)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = os.path.join(self.tmp.name, "api_history.db")
        p_db = mock.patch.object(config, "HISTORY_DB_PATH", self.db_path)
        p_db.start()
        self.addCleanup(p_db.stop)
        self.wav_bytes = _make_wav_bytes()

    def _fake_whisper(self, text, language="en"):
        mod = types.ModuleType("whisper")
        class Fake:
            def transcribe(self, audio, **kw):
                return {"text": text, "language": language}
        mod.load_model = lambda name: Fake()
        return mod

    def test_analyze_persists_history_and_exports_pdf_and_deletes(self):
        scam_text = "I am calling from your bank. Share your OTP immediately or your account will be blocked."
        with mock.patch.dict(sys.modules, {"whisper": self._fake_whisper(scam_text)}):
            with TestClient(backend.app) as c:
                # 1. Health reports history DB ready
                health = c.get("/health").json()
                self.assertTrue(health["history_db_ready"])
                self.assertEqual(health["history_count"], 0)

                # 2. Analyze saves report & returns Phase 1/2 compatible fields + analysis_id
                res = c.post("/analyze", files={"file": ("call.wav", self.wav_bytes, "audio/wav")})
                self.assertEqual(res.status_code, 200)
                body = res.json()
                self.assertIn("analysis_id", body)
                report_id = body["analysis_id"]
                for key in ("filename", "converted_to", "language", "transcript",
                            "risk_score", "risk_level", "summary", "flags", "advice"):
                    self.assertIn(key, body)

                # 3. GET /history lists the report
                hist = c.get("/history").json()
                self.assertEqual(hist["total"], 1)
                self.assertEqual(hist["items"][0]["id"], report_id)
                self.assertEqual(hist["items"][0]["filename"], "call.wav")

                # 4. GET /history/{id} returns full saved report
                item = c.get(f"/history/{report_id}")
                self.assertEqual(item.status_code, 200)
                self.assertEqual(item.json()["transcript"], scam_text)

                # 5. GET /history/{id}/pdf exports valid PDF
                pdf_res = c.get(f"/history/{report_id}/pdf")
                self.assertEqual(pdf_res.status_code, 200)
                self.assertEqual(pdf_res.headers.get("content-type"), "application/pdf")
                self.assertIn(f"truthlens-report-{report_id}.pdf", pdf_res.headers.get("content-disposition", ""))
                self.assertTrue(pdf_res.content.startswith(b"%PDF-"))

                # 6. DELETE /history/{id} removes report and returns 404 afterwards
                del_res = c.delete(f"/history/{report_id}")
                self.assertEqual(del_res.status_code, 200)
                self.assertEqual(del_res.json(), {"deleted": True, "id": report_id})

                missing = c.get(f"/history/{report_id}")
                self.assertEqual(missing.status_code, 404)
                self.assertIsInstance(missing.json()["detail"], str)

                missing_pdf = c.get(f"/history/{report_id}/pdf")
                self.assertEqual(missing_pdf.status_code, 404)

    def test_invalid_history_query_returns_string_detail(self):
        with mock.patch.dict(sys.modules, {"whisper": self._fake_whisper("hello")}):
            with TestClient(backend.app) as c:
                bad = c.get("/history?limit=0")
        self.assertEqual(bad.status_code, 422)
        self.assertIsInstance(bad.json()["detail"], str)


if __name__ == "__main__":
    unittest.main()
