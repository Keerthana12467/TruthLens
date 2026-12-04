TRUTHLENS — VOICE SAFETY INTELLIGENCE (PHASE 3)
=================================================

Files:
- index.html, style.css, script.js: frontend UI (unchanged)
- backend.py: FastAPI backend
    * GET  /                    - service metadata
    * GET  /health              - FFmpeg, Whisper, ML mode, and SQLite status
    * POST /analyze             - audio normalization, Whisper transcription, NLP + ML risk analysis, saves report to SQLite
    * GET  /history             - list saved analysis summaries (supports ?limit=&offset=)
    * GET  /history/{id}        - retrieve individual saved report
    * DELETE /history/{id}      - delete a saved report
    * GET  /history/{id}/pdf    - export a saved safety report as PDF (ReportLab)
- config.py: environment-overridable configuration
- services/audio_processor.py: FFmpeg auto-detection, validation, WAV normalization, cleanup
- services/transcription.py: thread-safe Whisper speech-to-text service
- services/nlp_analyzer.py: NLP suspicious-pattern detector with negation & span highlights
- services/ml_classifier.py: TF-IDF + Logistic Regression training/evaluation & demo fallback
- services/risk_engine.py: explainable combined NLP + ML risk assessment engine
- services/history_store.py: SQLite persistent analysis history (no audio files stored)
- services/pdf_reporter.py: ReportLab PDF safety report generator
- services/errors.py: shared ServiceError exception type
- tests/test_phase1.py: Phase 1 audio, transcription & API tests
- tests/test_phase2.py: Phase 2 NLP, ML training/evaluation & risk-engine tests
- tests/test_phase3.py: Phase 3 SQLite history, PDF export & API tests
- requirements.txt: Python dependencies

IMPORTANT
- Uploaded audio files are processed in temporary directories and deleted immediately after
  transcription; SQLite stores metadata, transcripts, and risk reports only.
- If no labelled dataset exists at data/transcripts.csv (or RISK_DATASET_PATH), the ML module
  runs in a clearly labelled synthetic DEMO FALLBACK mode (is_demo_fallback=true,
  trained_on_real_dataset=false) and PDF/API reports mark ML scores as experimental and not
  validated real-world accuracy.
- First Whisper run may download the selected model ('base' by default) and take a while.
- Keep this local during development. Do not expose it publicly without authentication,
  upload limits, privacy review, and security hardening.
- Only analyze recordings you own or have permission to use.

SETUP (Windows PowerShell)
==========================

1) Install Python dependencies (Python 3.11 recommended):
   python -m pip install -r requirements.txt

2) FFmpeg (automatic detection + manual fallback):
   The backend automatically checks:
   - FFMPEG_PATH environment variable (file or folder containing ffmpeg.exe)
   - System PATH (ffmpeg)
   - Common Windows locations (C:\ffmpeg\bin, Program Files, WinGet, Scoop,
     Chocolatey, and extracted ffmpeg* folders under your Downloads directory)

   If FFmpeg is not installed on your computer:
   Option A (WinGet):
     winget install Gyan.FFmpeg
   Option B (Manual ZIP):
     Download an essentials build from https://www.gyan.dev/ffmpeg/builds/,
     extract it, and either add its bin folder to your Windows PATH or set
     FFMPEG_PATH in your PowerShell session before starting the backend:
     $env:FFMPEG_PATH = "C:\path\to\ffmpeg\bin"

3) Optional — Train & evaluate the ML model on your own labelled dataset:
   Provide a CSV with columns 'text' (or 'transcript') and 'label' (0/1 or legitimate/suspicious):
   python -m services.ml_classifier --dataset path\to\transcripts.csv

4) Run all automated tests (Phases 1, 2, and 3):
   python -m unittest discover -s tests -t . -v

5) Start the backend server:
   python -m uvicorn backend:app --reload --host 127.0.0.1 --port 8000

   Verify health check in your browser:
   http://127.0.0.1:8000/health

6) Open the frontend:
   Open index.html with VS Code Live Server (http://127.0.0.1:5500 or http://localhost:5500).
   Leave the backend terminal running. Upload an audio file and click "Analyze recording".
