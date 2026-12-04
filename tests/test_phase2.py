"""Phase 2 tests: NLP pattern detection, negation, ML training/evaluation, demo fallback & API.
Run from the project root:  python -m unittest discover -s tests -t . -v
"""
import csv
import json
import os
import sys
import tempfile
import types
import unittest
import wave
import math
import struct
from pathlib import Path
from unittest import mock

import config
from services import audio_processor as ap
from services import ml_classifier as ml
from services import nlp_analyzer as nlp
from services import risk_engine
from services import transcription as tr


class NLPAnalyzerTests(unittest.TestCase):
    def test_detects_all_six_categories_and_exact_highlights(self):
        transcript = (
            "I am calling from your bank. Your account will be blocked immediately! "
            "Share your OTP and transfer money right now, or click this link https://fake.example/login."
        )
        res = nlp.analyze_transcript(transcript, language="en")
        cats = {item["category"] for item in res.matched_patterns}
        self.assertEqual(
            cats,
            {
                "Impersonation cue",
                "Threat or intimidation",
                "Urgency or pressure",
                "OTP or credential request",
                "Payment or transfer request",
                "Suspicious link or verification request",
            },
        )
        self.assertGreaterEqual(res.nlp_score, 80)
        self.assertTrue(res.highlights)
        # Verify exact substring alignment in original transcript
        for h in res.highlights:
            self.assertEqual(transcript[h.start:h.end], h.text)
        self.assertIn("Share your OTP", res.matched_phrases)

    def test_word_boundary_prevents_false_substring_match(self):
        res = nlp.analyze_transcript("Let us discuss the urgentcare clinic schedule and pinball game.")
        self.assertEqual(res.matched_phrases, ())
        self.assertEqual(res.nlp_score, 0)

    def test_negation_and_protective_advice_mitigated(self):
        transcript = (
            "Our bank will never ask for your password. "
            "Do not share your OTP or transfer money to unknown callers."
        )
        res = nlp.analyze_transcript(transcript)
        self.assertEqual(res.nlp_score, 0)
        self.assertEqual(res.matched_phrases, ())
        self.assertTrue(len(res.mitigated_cues) >= 2)

    def test_coercive_conditional_not_treated_as_protective_negation(self):
        transcript = "If you don't pay now, your account will be blocked immediately."
        res = nlp.analyze_transcript(transcript)
        cats = {item["category"] for item in res.matched_patterns}
        self.assertIn("Payment or transfer request", cats)
        self.assertIn("Threat or intimidation", cats)
        self.assertIn("Urgency or pressure", cats)

    def test_empty_and_short_transcripts(self):
        empty = nlp.analyze_transcript("   ")
        self.assertTrue(empty.is_empty)
        self.assertEqual(empty.nlp_score, 0)

        short = nlp.analyze_transcript("Hello there")
        self.assertFalse(short.is_empty)
        self.assertTrue(short.is_short)
        self.assertEqual(short.nlp_score, 0)


class MLClassifierTests(unittest.TestCase):
    def setUp(self):
        ml.reset_cached_model()
        self.addCleanup(ml.reset_cached_model)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_demo_fallback_is_clearly_labelled(self):
        with mock.patch.object(config, "RISK_MODEL_PATH", os.path.join(self.tmp.name, "missing.joblib")), \
             mock.patch.object(config, "RISK_DATASET_PATH", os.path.join(self.tmp.name, "missing.csv")):
            bundle = ml.get_classifier(force_reload=True)
        self.assertEqual(bundle.model_source, "demo_fallback")
        self.assertTrue(bundle.is_demo_fallback)
        self.assertFalse(bundle.trained_on_real_dataset)

    def test_demo_fallback_self_evaluation_metrics_format(self):
        bundle = ml.build_demo_fallback_bundle(include_eval=True)
        self.assertTrue(bundle.is_demo_fallback)
        self.assertFalse(bundle.trained_on_real_dataset)
        for key in ("accuracy", "precision", "recall", "f1_score", "confusion_matrix"):
            self.assertIn(key, bundle.metrics)
        cm = bundle.metrics["confusion_matrix"]["matrix"]
        self.assertEqual(len(cm), 2)
        self.assertEqual(len(cm[0]), 2)

    def test_train_and_evaluate_with_real_csv_dataset(self):
        csv_path = os.path.join(self.tmp.name, "dataset.csv")
        model_path = os.path.join(self.tmp.name, "model.joblib")
        metrics_path = os.path.join(self.tmp.name, "metrics.json")

        rows = [
            ("I am calling from your bank, share your OTP immediately.", "suspicious"),
            ("Your account will be suspended unless you transfer money right now.", "suspicious"),
            ("Police are coming, pay the fine via gift card today.", "suspicious"),
            ("Click this link to update your KYC and enter your banking PIN.", "suspicious"),
            ("Unauthorized transaction detected, tell me your verification code.", "suspicious"),
            ("You will be arrested unless you wire the clearance fee now.", "suspicious"),
            ("Verify your account at http://bad.example and share password.", "suspicious"),
            ("Urgent legal action pending, send money immediately.", "suspicious"),
            ("Hi mom, I arrived safely and will call you after dinner.", "legitimate"),
            ("Can we move tomorrow's project review meeting to three PM?", "legitimate"),
            ("Your dental checkup is confirmed for Tuesday morning.", "legitimate"),
            ("The grocery order was delivered to the reception desk.", "legitimate"),
            ("Please send the updated presentation slides before noon.", "legitimate"),
            ("Happy anniversary, wishing you both a wonderful evening.", "legitimate"),
            ("Let us meet at the library café after the lecture.", "legitimate"),
            ("Thanks for helping with the homework assignment yesterday.", "legitimate"),
        ]
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["text", "label"])
            writer.writerows(rows)

        with mock.patch.object(config, "RISK_MODEL_PATH", model_path), \
             mock.patch.object(config, "RISK_DATASET_PATH", csv_path), \
             mock.patch.object(config, "RISK_METRICS_PATH", metrics_path):
            bundle = ml.train_and_evaluate(csv_path, model_path, metrics_path, test_size=0.25)
            self.assertEqual(bundle.model_source, "trained_dataset")
            self.assertFalse(bundle.is_demo_fallback)
            self.assertTrue(bundle.trained_on_real_dataset)
            self.assertTrue(os.path.isfile(model_path))
            self.assertTrue(os.path.isfile(metrics_path))

            saved_metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
            for key in ("accuracy", "precision", "recall", "f1_score", "confusion_matrix"):
                self.assertIn(key, saved_metrics)
            self.assertTrue(saved_metrics["trained_on_real_dataset"])

            reloaded = ml.get_classifier(force_reload=True)
            self.assertEqual(reloaded.model_source, "trained_dataset")
            self.assertFalse(reloaded.is_demo_fallback)
            self.assertTrue(reloaded.trained_on_real_dataset)

    def test_invalid_small_or_single_class_dataset_rejected(self):
        bad_csv = os.path.join(self.tmp.name, "bad.csv")
        with open(bad_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["text", "label"])
            for i in range(12):
                writer.writerow([f"Normal sample {i}", "legitimate"])
        with self.assertRaises(ml.MLClassifierError) as cm:
            ml.load_labelled_dataset(bad_csv)
        self.assertEqual(cm.exception.code, "single_class_dataset")


class RiskEngineTests(unittest.TestCase):
    def setUp(self):
        ml.reset_cached_model()
        self.addCleanup(ml.reset_cached_model)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p1 = mock.patch.object(config, "RISK_MODEL_PATH", os.path.join(self.tmp.name, "none.joblib"))
        p2 = mock.patch.object(config, "RISK_DATASET_PATH", os.path.join(self.tmp.name, "none.csv"))
        p1.start(); p2.start()
        self.addCleanup(p1.stop); self.addCleanup(p2.stop)

    def test_suspicious_transcript_high_risk(self):
        res = risk_engine.assess_transcript(
            "I am calling from your bank. Share your OTP immediately or your account will be blocked.",
            language="en",
        )
        self.assertEqual(res["risk_level"], "HIGH")
        self.assertEqual(res["classification"], "suspicious")
        self.assertGreaterEqual(res["risk_score"], 60)
        self.assertTrue(res["flags"])
        self.assertTrue(res["highlights"])
        self.assertIn("Share your OTP", res["matched_phrases"])
        self.assertTrue(res["is_demo_fallback"])

    def test_legitimate_transcript_low_risk(self):
        res = risk_engine.assess_transcript(
            "Hi mom, I just reached the station and will be home in twenty minutes for dinner.",
            language="en",
        )
        self.assertEqual(res["risk_level"], "LOW")
        self.assertEqual(res["classification"], "legitimate")
        self.assertLess(res["risk_score"], 30)
        self.assertEqual(res["flags"], [])

    def test_negated_safety_reminder_is_not_flagged_high(self):
        res = risk_engine.assess_transcript(
            "Remember our bank will never ask for your password, and never share your OTP with anyone.",
            language="en",
        )
        self.assertEqual(res["risk_level"], "LOW")
        self.assertEqual(res["classification"], "legitimate")
        self.assertEqual(res["flags"], [])
        self.assertTrue(res["mitigated_cues"])

    def test_empty_short_and_non_english_uncertain(self):
        empty = risk_engine.assess_transcript("", language="en")
        self.assertEqual(empty["risk_level"], "UNCERTAIN")
        self.assertEqual(empty["classification"], "uncertain")
        self.assertEqual(empty["risk_score"], 0)

        short = risk_engine.assess_transcript("Okay bye", language="en")
        self.assertEqual(short["risk_level"], "UNCERTAIN")
        self.assertEqual(short["classification"], "uncertain")

        non_en = risk_engine.assess_transcript("नमस्ते, कल सुबह दस बजे मिलते हैं।", language="hi")
        self.assertEqual(non_en["risk_level"], "UNCERTAIN")
        self.assertEqual(non_en["classification"], "uncertain")

    def test_short_explicit_otp_request_still_flagged(self):
        res = risk_engine.assess_transcript("Share your OTP", language="en")
        self.assertEqual(res["classification"], "suspicious")
        self.assertIn(res["risk_level"], ("MODERATE", "HIGH"))
        self.assertIn("Share your OTP", res["matched_phrases"])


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
class Phase2ApiTests(unittest.TestCase):
    def setUp(self):
        tr._model = None
        ml.reset_cached_model()
        self.addCleanup(setattr, tr, "_model", None)
        self.addCleanup(ml.reset_cached_model)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p_db = mock.patch.object(config, "HISTORY_DB_PATH", os.path.join(self.tmp.name, "p2_history.db"))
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

    def test_health_includes_ml_status(self):
        with mock.patch.dict(sys.modules, {"whisper": self._fake_whisper("hello")}):
            with TestClient(backend.app) as c:
                body = c.get("/health").json()
        self.assertEqual(body["status"], "ok")
        self.assertIn("ml_model_source", body)
        self.assertIn("ml_is_demo_fallback", body)
        self.assertIn("ml_trained_on_real_dataset", body)

    def test_analyze_suspicious_and_legitimate_preserve_phase1_contract(self):
        scam_text = "I am calling from your bank. Share your OTP immediately or your account will be blocked."
        with mock.patch.dict(sys.modules, {"whisper": self._fake_whisper(scam_text)}):
            with TestClient(backend.app) as c:
                r = c.post("/analyze", files={"file": ("scam.wav", self.wav_bytes, "audio/wav")})
        self.assertEqual(r.status_code, 200)
        scam_body = r.json()
        for key in (
            "filename", "converted_to", "language", "transcript",
            "risk_score", "risk_level", "summary", "flags", "advice",
            "classification", "matched_phrases", "highlights", "ml_probability",
            "model_source", "is_demo_fallback", "score_breakdown",
        ):
            self.assertIn(key, scam_body)
        self.assertEqual(scam_body["risk_level"], "HIGH")
        self.assertEqual(scam_body["classification"], "suspicious")

        tr._model = None
        safe_text = "Hi, just letting you know the meeting moved to four PM tomorrow afternoon."
        with mock.patch.dict(sys.modules, {"whisper": self._fake_whisper(safe_text)}):
            with TestClient(backend.app) as c:
                r2 = c.post("/analyze", files={"file": ("safe.wav", self.wav_bytes, "audio/wav")})
        self.assertEqual(r2.status_code, 200)
        safe_body = r2.json()
        self.assertEqual(safe_body["risk_level"], "LOW")
        self.assertEqual(safe_body["classification"], "legitimate")
        self.assertEqual(safe_body["flags"], [])


if __name__ == "__main__":
    unittest.main()
