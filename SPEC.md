# Focus Notes

## Project Goal

A full‑stack web application that lets users capture handwritten or typed notes, runs vision analysis, deduplicates entries, generates style‑matched notes, provides distraction nudges, and displays a pattern dashboard for reviewing habits over time.

## Phase Plan

1. Scaffold – Set up the project structure (backend, frontend, sample_notes) and basic FastAPI + static HTML.
2. Screen Capture – Integrate a client‑side canvas or library to capture user screens or camera frames.
3. Vision Analysis – Send captured images to a vision model (Glyph‑Cluster API) for OCR/content extraction.
4. Dedup Buffer – Implement a duplicate‑detection routine using cosine similarity (threshold 0.85) and a 20 s dwell time.
5. Style‑Matched Note Generation – Transform extracted text into notes matching the user's style (English/Hindi mix, tone, bullet vs prose, abbreviations).
6. Distraction Nudges – Periodically check the last 5 classifications; if 3+ are "distracted", fire a browser notification.
7. Pattern Dashboard – Cluster saved note embeddings (k‑means) and summarise each cluster's theme using the LLM.

## Decisions Log

Stage 1 complete: scaffold created.

Capture interval: 15 seconds. Frames temporarily saved to captures/ folder for debugging.

Similarity threshold: 0.85 (tunable constant `SIMILARITY_THRESHOLD` in `backend/main.py`). Dwell time: 20 seconds before a topic can be finalized (constant `MIN_DWELL_SECONDS` in `backend/main.py`).

Nudge threshold: 3 out of the last 5 classifications (`classification_history` in `backend/main.py`). If 3+ of the last 5 captured states are "distracted", a distraction nudge is triggered.

Audio capture: activated when the user shares audio via `getDisplayMedia({ video: true, audio: true })`. The frontend uses `MediaRecorder` to record ~10‑second chunks of the shared tab's audio track and POSTs them to `/audio-capture`. The backend saves chunks to `audio_captures/` and attempts transcription using `faster-whisper` (if installed) or a Glyph‑Cluster fallback model. Audio is **optional** — if no audio track is present the capture silently continues without recording. The result merged into the analysis output as `"transcript": "..."` (or `null`), combined with the visual topic text before feeding the dedup buffer and note generator.

Style guide: cached as `style_guide.txt` in `backend/` (generated from `sample_notes/` and stored handwriting images via `ensure_style_guide()` in `backend/main.py`). If your writing style changes, delete `style_guide.txt` or use `POST /reanalyze-style` / `POST /style-guide/refresh` to regenerate it automatically.

Conditional Language Mixing (replaces fixed uniform ratio):
- When `generate_style_guide()` analyzes `sample_notes/` and stored handwriting photos, it classifies **each sample individually** as `pure English`, `light Hindi mixing`, or `heavy Hinglish` alongside its structure analysis.
- That pattern is saved in `style_guide.txt` under the **`Per-Sample Language Mix Classification`** and **`Conditional Language-Mix Mapping`** bullet sections (derived from actual samples, not an assumed ratio).
- During note generation (`_build_note_prompt()`), the prompt instructs the model to **first consider the topic's nature** (technical/academic vs conceptual/casual) and follow the **Conditional Language-Mix Mapping** in `style_guide.txt` rather than applying a fixed ratio everywhere.
- Fallback when sample variety is insufficient: both the style guide fallback (`ensure_style_guide()` / `infer_local_style_guide()`) and `_build_note_prompt()` default to matching the primary language of the finalized topic's own description/transcript (e.g., an English lecture stays pure English; an explanation with Hindi in the audio stays mixed Hinglish).

Similarity-based note retrieval (additive to `style_guide.txt`): before generating a new note for a finalized topic, `backend/main.py` embeds the topic text via `get_embedding()` and queries the SQLite `notes` table (`retrieve_similar_notes()`) for up to `NOTE_RETRIEVAL_TOP_K = 5` (top 3–5) existing notes whose stored embedding has cosine similarity `>= NOTE_RETRIEVAL_SIMILARITY_THRESHOLD` (`0.25`).
- If similar notes are found, they are passed into the prompt (`"Here's how I've written about related topics before: [retrieved notes]. Continue in that voice, and avoid repeating what's already covered — add new information instead."`) instead of the static 2 examples, while keeping `style_guide.txt` in the prompt.
- Fallback behavior: if no existing notes meet the `0.25` similarity threshold (e.g., for the very first notes or unrelated topics), generation falls back to the 2 static examples from `sample_notes/` (or built-in placeholder examples if fewer than 2 exist).

Vision analysis approach: Glyph‑Cluster API (chosen because Ollama is not installed on this platform). The API returns a JSON object conforming to the following schema:

JSON schema for analysis results:
{
  "description": "string",
  "state": "'studying' | 'distracted' | 'neutral'",
  "topic": "string | null"
}

JSON schema for analysis with transcript:
{
  "description": "string",
  "state": "'studying' | 'distracted' | 'neutral'",
  "topic": "string | null",
  "transcript": "string | null"
}

JSON schema for a saved note:
{
  "id": integer,
  "topic": "string",
  "content": "string",
  "created_at": "ISO‑8601 timestamp",
  "updated_at": "ISO‑8601 timestamp | null",
  "was_edited": boolean,
  "embedding": [float, ...]
}

Feedback & Style Guide Refresh:
- `PATCH /notes/{id}`: Accepts `{"content": "..."}` to manually edit a generated note's wording or tone. Updates `content` in the `notes` table, sets `was_edited = true` (stored as `1` in SQLite), and records `updated_at`.
- `POST /style-guide/refresh`: Manually triggers `regenerate_style_guide()`, which pulls the 10 most recently edited notes (`was_edited = true`, ordered by `COALESCE(updated_at, created_at) DESC`) together with up to 5–10 original files from `sample_notes/` and asks the LLM to regenerate and overwrite `style_guide.txt`.
- When to call `/style-guide/refresh`: Call it periodically or manually after editing several generated notes via `PATCH /notes/{id}` so future note generation adapts to your corrections.

Writing Model Configuration & Comparison:
- `WRITING_MODEL` (env var or constant in `backend/main.py`, default `"glyph-cluster"`): Separates note-writing model selection from vision/audio analysis (`analyze_image()`, `transcribe_audio_base64()` remain on the vision/audio model). Valid options in `AVAILABLE_WRITING_MODELS`: `"nemotron-3.5-lightning-free"`, `"glyph-cluster"`, and `"beam-contributor"`.
- `POST /test-writing-model`: Accepts `{"topic": "...", "description": "...", "transcript": "..."}`, reuses Stage 8 similarity-based note retrieval (`retrieve_similar_notes()`), and returns generated notes from all three models side by side (`results` keyed by model name) without saving any of them to SQLite.

Floating Draggable Notes Panel:
- Self-contained frontend component (`#floatingNotePanel` + isolated IIFE `<script>`) in `frontend/index.html`, styled as a fixed-position compact card (`300px` wide, default top-right).
- Draggable anywhere on screen via plain JS `mousedown` / `mousemove` / `mouseup` listeners on `#floatingNoteHeader` (no external libraries).
- Includes a minimize/collapse toggle button (`#floatingNoteToggle`) so it does not block the lecture video when not needed.
- Polling endpoint: `GET /notes?latest=true` (added to `backend/main.py` using `ORDER BY created_at DESC LIMIT 1`, returning `{"note": <latest_or_null>, "notes": [...]}`). The panel polls this endpoint every `12` seconds and displays the latest note's topic, timestamp, text content, and optional `diagram` field if present.

Math Rendering (KaTeX):
- Added KaTeX (`0.16.11`) CSS, core JS, and the `auto-render` extension via jsDelivr CDN in `frontend/index.html` (frontend-only, no backend changes).
- `window.renderFocusMath()` renders `$$...$$` (display) and `$...$` (inline) LaTeX segments into proper math symbols on page load and whenever notes update in both `#notesFeed` and `#floatingNotePanel`.

Paper-Page Note Styling:
- Individual notes in both the main dashboard (`.note-item`) and the floating draggable notes panel (`#floatingNoteBody`) render in a paper-page visual style: warm cream/off-white background (`--paper-bg`: `#f3ecdd` in dark mode, `#fbf7ef` in light mode), subtle horizontal ruled lines via `repeating-linear-gradient`, and a soft drop shadow.
- Fonts loaded via Google Fonts: **`Caveat`** (weights `600`, `700`) for handwritten-style note headings (`.note-topic`, `#floatingNoteTopic`), and **`Lora`** (serif, weights `400`, `600`) for readable body text.
- Inline math (KaTeX) and optional diagram blocks (`.note-diagram`, `#floatingNoteDiagram`) have transparent backgrounds and no borders so they blend directly into the ruled paper page. Purely visual/CSS with no backend changes.
