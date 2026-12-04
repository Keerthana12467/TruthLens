TRUTHLENS — AUTOMATIC AUDIO FORMAT CONVERSION + WHISPER BACKEND
=================================================================

Files:
- index.html, style.css, script.js: frontend
- backend.py: FastAPI backend; FFmpeg normalizes supported inputs to WAV and Whisper transcribes
- requirements.txt: Python dependencies

IMPORTANT
- This accepts common audio formats and any format your installed FFmpeg build can decode.
  No software can promise literally every format or damaged file.
- The displayed risk score is a simple keyword heuristic for an academic prototype, NOT a validated ML model,
  not a probability, and not proof that a call is fraudulent.
- First Whisper run may download the selected model and take a while.
- Keep this local during development. Do not expose it publicly without authentication, upload limits,
  privacy review, and security hardening.
- Only analyze recordings you have permission to use.

SETUP (Windows PowerShell, VS Code terminal)
============================================

1) Open the project folder in VS Code and copy these files into your existing folder.
   Replace the old index.html, style.css and script.js with the versions in this package.
   Keep a backup first if you want to preserve your old versions.

2) Install backend dependencies:
   python -m pip install -r requirements.txt

3) Confirm FFmpeg works in the SAME terminal:
   ffmpeg -version

   If not, temporarily add your FFmpeg bin folder to PATH for this terminal, for example:
   $env:Path += ";C:\Users\kj565\Downloads\ffmpeg-9.0.2-essentials_build\ffmpeg-9.0.2-essentials_build\bin"

   The backend includes a fallback path matching the setup used while building this package.
   If your FFmpeg is stored elsewhere, edit get_ffmpeg() in backend.py and change that fallback path.

4) Start the backend:
   python -m uvicorn backend:app --reload --host 127.0.0.1 --port 8000

   You should see Uvicorn running at http://127.0.0.1:8000.
   Optional health check: open http://127.0.0.1:8000/health in your browser.

5) Open index.html with VS Code Live Server.
   Leave the backend terminal running. Upload an audio file and click Analyze recording.

Troubleshooting:
- "Form data requires python-multipart": run python -m pip install python-multipart
- FFmpeg not found: ensure the FFmpeg bin directory contains ffmpeg.exe and is on PATH in the backend terminal.
- Whisper model download: the first analysis needs internet access to download the model.
- Browser says failed to fetch: start the backend, check the port, and open the frontend using Live Server.
- Format not supported: FFmpeg may not include a decoder for that codec, or the file may be corrupted/encrypted.
- If install fails on your Python version, use a compatible Python environment (Python 3.11 is a practical choice for Whisper/PyTorch).

JUDGE DEMO TALKING POINT
========================
"The user uploads their original audio. The backend automatically converts supported formats into a standard WAV format using FFmpeg, so the user does not have to convert it manually. Whisper then transcribes the speech, and our prototype checks the transcript for configured warning patterns. The score is an explainable heuristic, not a definitive fraud verdict."
