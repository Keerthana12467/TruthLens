TRUTHLENS — VOICE SAFETY INTELLIGENCE (PHASE 1)
=================================================

Files:
- index.html, style.css, script.js: frontend UI (unchanged)
- backend.py: FastAPI backend (GET /, GET /health, POST /analyze)
- config.py: environment-overridable configuration
- services/audio_processor.py: FFmpeg auto-detection, validation, WAV normalization, cleanup
- services/transcription.py: thread-safe Whisper speech-to-text service
- services/errors.py: shared ServiceError exception type
- tests/test_phase1.py: Phase 1 unit and FastAPI API tests
- requirements.txt: Python dependencies

IMPORTANT
- Accepts common audio formats and any format your installed FFmpeg build can decode.
- The Phase 1 displayed risk score is a simple keyword heuristic for an academic prototype,
  NOT a validated ML model, not a probability, and not proof that a call is fraudulent.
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

   Confirm FFmpeg works:
   ffmpeg -version

   If FFmpeg is not installed on your computer:
   Option A (WinGet):
     winget install Gyan.FFmpeg
   Option B (Manual ZIP):
     Download an essentials build from https://www.gyan.dev/ffmpeg/builds/,
     extract it, and either add its bin folder to your Windows PATH or set
     FFMPEG_PATH in your PowerShell session before starting the backend:
     $env:FFMPEG_PATH = "C:\path\to\ffmpeg\bin"

3) Run automated Phase 1 tests:
   python -m unittest discover -s tests -t . -v

4) Start the backend server:
   python -m uvicorn backend:app --reload --host 127.0.0.1 --port 8000

   Verify health check in your browser:
   http://127.0.0.1:8000/health

5) Open the frontend:
   Open index.html with VS Code Live Server (http://127.0.0.1:5500 or http://localhost:5500).
   Leave the backend terminal running. Upload an audio file and click "Analyze recording".

Troubleshooting:
- "Form data requires python-multipart": run python -m pip install python-multipart
- FFmpeg not found: install FFmpeg via WinGet or set $env:FFMPEG_PATH to the folder containing ffmpeg.exe.
- Whisper model download: the first analysis needs internet access to download the model.
- Browser says failed to fetch: ensure the backend is running at http://127.0.0.1:8000 and open index.html via Live Server.
- Format not supported: FFmpeg may not include a decoder for that codec, or the file may be corrupted/encrypted.
