# Focus Notes

## Project Goal

A full‑stack web application that lets users capture handwritten or typed notes, runs vision analysis via Ollama, deduplicates entries, generates style‑matched Hinglish notes, provides distraction nudges, and displays a pattern dashboard for reviewing habits over time.

## Phase Plan

1. Scaffold – Set up the project structure (backend, frontend, sample_notes) and basic FastAPI + static HTML.
2. Screen Capture – Integrate a client‑side canvas or library to capture user screens or camera frames.
3. Vision Analysis via Ollama – Send captured images to a local Ollama model for OCR/content extraction.
4. Dedup Buffer – Implement a duplicate‑detection routine to avoid redundant notes.
5. Style‑Matched Hinglish Note Generation – Transform extracted text into Hinglish using a prescribed style template.
6. Distraction Nudges – Add periodic visual/audio prompts to keep the user focused.
7. Pattern Dashboard – Render analytics (frequency, topics, timing) from stored notes.

## Decisions Log

Stage 1 complete: scaffold created.

Capture interval: 15 seconds. Frames temporarily saved to captures/ folder for debugging.

Similarity threshold: 0.85 (tunable constant `SIMILARITY_THRESHOLD` in `backend/main.py`). Dwell time: 20 seconds before a topic can be finalized (constant `MIN_DWELL_SECONDS` in `backend/main.py`).

Nudge threshold: 3 out of the last 5 classifications (`classification_history` in `backend/main.py`). If 3+ of the last 5 captured states are "distracted", a distraction nudge is triggered.

Style guide: cached as `style_guide.txt` in the project root. The file is generated once from the notes in `sample_notes/` using the Glyph‑Cluster LLM (function `ensure_style_guide()` in `backend/main.py`). If your writing style changes, simply delete `style_guide.txt` or set the environment variable `FORCE_STYLE_GUIDE=1` and restart the app; it will be regenerated automatically.


Vision analysis prompt (Ollama):
"""You are an assistant for a focus-note taking app. Look at the provided image (a screenshot or webcam frame) and answer the following:

1. Give a brief description of what you see (text, UI, etc.) in one sentence.
2. Determine the user's current state: "studying", "distracted", or "neutral". Choose the most appropriate.
3. If you see any clear topic (e.g., "math homework", "reading article", "coding task"), write it as a short phrase; otherwise set topic to null.

Return **only** a JSON object with the keys: "description", "state", "topic". No surrounding text, no markdown.

Example:
{
  "description": "A student reading a textbook on a desk",
  "state": "studying",
  "topic": "biology textbook"
}
"""

Vision analysis approach: Glyph‑Cluster API (chosen because Ollama is not installed on this platform). The API returns a JSON object conforming to the following schema:

JSON schema for analysis results:
{
  "description": "string",
  "state": "'studying' | 'distracted' | 'neutral'",
  "topic": "string | null"
}
