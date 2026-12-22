# FocusLens

Captures your screen + audio while you study and turns them into notes in
your own style. Vision and note-writing run **locally via Ollama** — no API
key, no quota. Gemini is used only for optional diagram illustrations.

## Setup

### 1. Ollama (vision + text model)

Install Ollama from https://ollama.com, then pull the models:

```bash
ollama pull qwen3-vl:4b        # vision + text: screenshots, OCR, notes
ollama pull nomic-embed-text   # optional: embeddings for note retrieval
```

Smaller/faster: `qwen3-vl:2b`. Larger/better: `qwen3-vl:8b`.
Override with `OLLAMA_VISION_MODEL` / `OLLAMA_TEXT_MODEL` / `OLLAMA_HOST`
(see `.env.example`). Make sure Ollama is running (`ollama serve`, or the
desktop app) before starting the backend.

### 2. Python dependencies

```bash
python -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
# optional, for local audio transcription:
# pip install faster-whisper
```

### 3. Optional: Gemini diagram illustrations

Set `GOOGLE_AI_API_KEY` if you want hand-drawn diagram sketches in notes.
That is the **only** thing Gemini is used for — never per-frame analysis.

## Run the Backend

```bash
# From the repo root
cd backend
uvicorn main:app --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000/health`.

## Run the Frontend

Open `frontend/index.html` in a browser, or serve it with a static server:

```bash
# optional: serve frontend via Python
cd frontend
python -m http.server 8080
```

Then visit `http://localhost:8080` – the page will fetch `/health` and display the status.

## Sample Notes

An empty directory `sample_notes/` is provided for you to add note files later.
