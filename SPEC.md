# Focus Notes

## Project Goal

A full‑stack web application that lets users capture handwritten or typed notes, runs vision analysis, deduplicates entries, generates style‑matched notes, provides distraction nudges, and displays a pattern dashboard for reviewing habits over time.

## Phase Plan

1. Scaffold – Set up the project structure (backend, frontend, sample_notes) and basic FastAPI + static HTML.
2. Screen Capture – Integrate a client‑side canvas or library to capture user screens or camera frames.
3. Vision Analysis – Send captured images to a local Ollama vision model (`OLLAMA_VISION_MODEL`, default `qwen3-vl:4b`) for OCR/content extraction.
4. Dedup Buffer – Implement a duplicate‑detection routine using cosine similarity (threshold 0.85) and a 20 s dwell time.
5. Style‑Matched Note Generation – Transform extracted text into notes matching the user's style (English/Hindi mix, tone, bullet vs prose, abbreviations).
6. Distraction Nudges – Periodically check the last 5 classifications; if 3+ are "distracted", fire a browser notification.
7. Pattern Dashboard – Cluster saved note embeddings (k‑means) and summarise each cluster's theme using the LLM.

## Decisions Log

Stage 1 complete: scaffold created.

Capture interval: 15 seconds. Frames temporarily saved to captures/ folder for debugging.

Similarity threshold: 0.85 (tunable constant `SIMILARITY_THRESHOLD` in `backend/main.py`). Dwell time: 20 seconds before a topic can be finalized (constant `MIN_DWELL_SECONDS` in `backend/main.py`).

Nudge threshold: 3 out of the last 5 classifications (`classification_history` in `backend/main.py`). If 3+ of the last 5 captured states are "distracted", a distraction nudge is triggered.

Audio capture: activated when the user shares audio via `getDisplayMedia({ video: true, audio: true })`. The frontend uses `MediaRecorder` to record ~10‑second chunks of the shared tab's audio track and POSTs them to `/audio-capture`. The backend saves chunks to `audio_captures/` and attempts transcription locally using `faster-whisper` (if installed; no cloud fallback). Audio is **optional** — if no audio track is present the capture silently continues without recording. The result merged into the analysis output as `"transcript": "..."` (or `null`), combined with the visual topic text before feeding the dedup buffer and note generator.

Style guide: cached as `style_guide.txt` in `backend/` (generated from `sample_notes/` and stored handwriting images via `ensure_style_guide()` in `backend/main.py`). If your writing style changes, delete `style_guide.txt` or use `POST /reanalyze-style` / `POST /style-guide/refresh` to regenerate it automatically.

Conditional Language Mixing (replaces fixed uniform ratio):
- When `generate_style_guide()` analyzes `sample_notes/` and stored handwriting photos, it classifies **each sample individually** as `pure English`, `light Hindi mixing`, or `heavy Hinglish` alongside its structure analysis.
- That pattern is saved in `style_guide.txt` under the **`Per-Sample Language Mix Classification`** and **`Conditional Language-Mix Mapping`** bullet sections (derived from actual samples, not an assumed ratio).
- During note generation (`_build_note_prompt()`), the prompt instructs the model to **first consider the topic's nature** (technical/academic vs conceptual/casual) and follow the **Conditional Language-Mix Mapping** in `style_guide.txt` rather than applying a fixed ratio everywhere.
- Fallback when sample variety is insufficient: both the style guide fallback (`ensure_style_guide()` / `infer_local_style_guide()`) and `_build_note_prompt()` default to matching the primary language of the finalized topic's own description/transcript (e.g., an English lecture stays pure English; an explanation with Hindi in the audio stays mixed Hinglish).

Similarity-based note retrieval (additive to `style_guide.txt`): before generating a new note for a finalized topic, `backend/main.py` embeds the topic text via `get_embedding()` and queries the SQLite `notes` table (`retrieve_similar_notes()`) for up to `NOTE_RETRIEVAL_TOP_K = 5` (top 3–5) existing notes whose stored embedding has cosine similarity `>= NOTE_RETRIEVAL_SIMILARITY_THRESHOLD` (`0.25`).
- If similar notes are found, they are passed into the prompt (`"Here's how I've written about related topics before: [retrieved notes]. Continue in that voice, and avoid repeating what's already covered — add new information instead."`) instead of the static 2 examples, while keeping `style_guide.txt` in the prompt.
- Fallback behavior: if no existing notes meet the `0.25` similarity threshold (e.g., for the very first notes or unrelated topics), generation falls back to the 2 static examples from `sample_notes/` (or built-in placeholder examples if fewer than 2 exist).

Vision analysis approach: local Ollama (`POST {OLLAMA_HOST}/api/chat`, default host `http://localhost:11434`, model `OLLAMA_VISION_MODEL` default `qwen3-vl:4b`; images sent as raw base64 in the message `images` array). No API key or quota; frames never leave the machine. Setup: install Ollama from https://ollama.com and `ollama pull qwen3-vl:4b` (2b = smaller/faster, 8b = larger/better). The model returns a JSON object conforming to the following schema:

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
  "illustration_path": "string | null",
  "embedding": [float, ...]
}

Feedback & Style Guide Refresh:
- `PATCH /notes/{id}`: Accepts `{"content": "..."}` to manually edit a generated note's wording or tone. Updates `content` in the `notes` table, sets `was_edited = true` (stored as `1` in SQLite), and records `updated_at`.
- `POST /style-guide/refresh`: Manually triggers `regenerate_style_guide()`, which pulls the 10 most recently edited notes (`was_edited = true`, ordered by `COALESCE(updated_at, created_at) DESC`) together with up to 5–10 original files from `sample_notes/` and asks the LLM to regenerate and overwrite `style_guide.txt`.
- When to call `/style-guide/refresh`: Call it periodically or manually after editing several generated notes via `PATCH /notes/{id}` so future note generation adapts to your corrections.

Writing Model Configuration & Comparison:
- `WRITING_MODEL` (env var, default `OLLAMA_TEXT_MODEL`, which defaults to `OLLAMA_VISION_MODEL` = `"qwen3-vl:4b"`): note writing runs on a local Ollama model, so one pulled model covers the whole app. `AVAILABLE_WRITING_MODELS` comes from the comma-separated `OLLAMA_WRITING_MODELS` env var (default: just `WRITING_MODEL`) for the side-by-side comparison endpoint; any locally pulled Ollama model name is valid.
- `POST /test-writing-model`: Accepts `{"topic": "...", "description": "...", "transcript": "..."}`, reuses Stage 8 similarity-based note retrieval (`retrieve_similar_notes()`), and returns generated notes from all three models side by side (`results` keyed by model name) without saving any of them to SQLite.

Floating Notes Panel (Document Picture-in-Picture with In-Page Fallback):
- Self-contained frontend component (`#floatingNotePanel` + isolated IIFE `<script>`) in `frontend/index.html`.
- Cross-tab visibility via **Document Picture-in-Picture API**: clicking **"Pop out notes"** (`#popOutNotesBtn`) calls `documentPictureInPicture.requestWindow({ width: 320, height: 400 })`, copies all stylesheets (Google Fonts, KaTeX CSS) and `<style>` blocks into the PiP window's document, and moves `#floatingNotePanel` into the always-on-top PiP window so it stays visible across all tabs (including YouTube or other apps).
- Window positioning and closing are handled natively by the OS/browser PiP window; the internal minimize/collapse toggle (`#floatingNoteToggle`) remains available inside it.
- Cross-tab drag-and-drop: `#floatingNoteBody` supports HTML5 `dragstart` (`text/plain` and `text/markdown`) so note content can be dragged straight from the PiP window (or fallback panel) into other apps/tabs.
- Fallback for unsupported browsers: feature-detects `'documentPictureInPicture' in window`. On browsers without Document PiP (e.g., Firefox/Safari), `#popOutNotesBtn` is disabled (`"PiP unavailable"`) and the panel falls back to the in-page fixed-position card (`300px` wide, default top-right) with plain JS `mousedown` / `mousemove` / `mouseup` dragging on `#floatingNoteHeader`.
- Polling endpoint: `GET /notes?latest=true` (added to `backend/main.py` using `ORDER BY created_at DESC LIMIT 1`, returning `{"note": <latest_or_null>, "notes": [...]}`). The panel polls every `12` seconds from the active window context (the PiP window's own `setInterval`/`fetch` when popped out) and returns cleanly to the main page on PiP `pagehide`.

Math & Markdown Rendering (Marked + KaTeX):
- Added `marked` (`12.0.2`) via jsDelivr CDN in `frontend/index.html` alongside KaTeX (`0.16.11`) CSS, core JS, and `auto-render` (frontend-only, no backend changes).
- Rendering order: `window.renderFocusMarkdown()` protects `$...$` / `$$...$$` math segments, converts Markdown (`**bold**`, `###` headings, `-` bullets, etc.) to HTML via `marked.parse()`, restores the math delimiters, and then `window.renderFocusMath()` runs KaTeX `auto-render` on the rendered HTML in both `#notesFeed` and `#floatingNotePanel`.

Paper-Page Note Styling:
- Individual notes in both the main dashboard (`.note-item`) and the floating/PiP notes panel (`#floatingNoteBody`) render in a plain paper-page visual style: warm cream/off-white background (`--paper-bg`: `#f3ecdd` in dark mode, `#fbf7ef` in light mode) and a soft drop shadow, with the repeating ruled-line pattern removed so text never overlaps lines.
- Fonts loaded via Google Fonts: **`Caveat`** (weights `600`, `700`) for handwritten-style note headings (`.note-topic`, `#floatingNoteTopic`, Markdown headings), and **`Lora`** (serif, weights `400`, `600`) for readable body text.
- Inline math (KaTeX) and optional diagram blocks (`.note-diagram`, `#floatingNoteDiagram`) have transparent backgrounds and no borders so they blend directly into the plain paper page. Purely visual/CSS with no backend changes.

Optional Note Illustrations (Google AI Studio / Gemini Image API):
- **Gemini is used only for this diagrammatic representation.** Per-frame vision analysis (`analyze_image()` / `call_llm()`), note writing and style analysis run locally on Ollama, and audio transcription on faster-whisper — never Gemini, so captured images do not burn Gemini quota. The illustration *decision* step also runs on Ollama; Gemini is called only when that decision is `"illustration"`.
- Environment variable: `GOOGLE_AI_API_KEY` (never hardcoded or committed; placeholder included in `.env.example`). Optional model override: `GEMINI_IMAGE_MODEL` (default `"gemini-2.5-flash-image"`).
- Illustration-prompt generation step (`_decide_visual_and_generate_illustration()` in `backend/main.py`): after a note's text content is finalized, the LLM chooses `"none"` (purely narrative/abstract topics), `"mermaid"` (exact structural relationships), or `"illustration"` (conceptual/visual diagrams). Only when `"illustration"` is chosen does it draft a short sketch prompt and send it to Gemini's image generation API styled as `"simple, minimal black-and-white line sketch, hand-drawn aesthetic, matching handwritten study notes — not a photorealistic or glossy AI-generated look."`
- Storage & DB column: generated images are saved under `backend/illustrations/` (served at `/illustrations/<filename>`) and linked via the new `illustration_path` column on the `notes` table. If `GOOGLE_AI_API_KEY` is unset or generation fails, the note still saves normally with `illustration_path = null`.
- Frontend display: rendered inline inside both `.note-item` and `#floatingNoteBody` with `mix-blend-mode: multiply` and no borders so black-and-white line sketches blend directly into the ruled paper card.
- Standalone test helper & endpoint (for verifying connection and output quality before wiring into `/capture`):
  - `generate_illustration(prompt_text)` in `backend/main.py`: reads `GOOGLE_AI_API_KEY` from `os.environ` (raises a clear `RuntimeError` if unset), calls Gemini's image generation API (`GEMINI_IMAGE_MODEL`, default `gemini-2.5-flash-image`), and returns raw image `bytes`.
  - `POST /test-illustration`: accepts `{"prompt": "..."}`, wraps it automatically with `"Simple, minimal black-and-white line sketch, hand-drawn aesthetic, matching handwritten study notes — not photorealistic, not glossy, not a typical AI-generated look. Clean lines only."`, saves the output to `backend/test_illustrations/test_illustration_<timestamp>.png`, and returns `{"status": "ok", "file_path": ..., "bytes": ...}`.
