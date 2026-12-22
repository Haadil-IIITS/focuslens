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

### Image-first style profile

Place real note photos in `sample_images/` at the repository root. Existing UI uploads under `sample_handwriting/` remain supported. Local reference photos are not exposed by the static upload mount. Image inputs are sent to the configured vision service; use only samples you are authorized to share. Private files are ignored by Git. With the documented backend working directory, `style_guide.txt` is in `backend/`.

The backend sends each reference separately, then merges the observations with typed samples and, on feedback refresh, edited notes. `POST /reanalyze-style` forces a new analysis; `POST /style-guide/refresh` includes recent corrections. Adding, replacing or removing photos invalidates the cached profile. Retry unsuccessful vision calls with reanalysis after restoring provider access.

1. **Visual structure and layout (primary):** page-by-page handwriting, headings, underlines, bullets, boxes, indentation, sketches and margin relationships.
2. **Language and voice (secondary):** language mix, sentence length, tone and abbreviations. Text cannot authorize a symbol.
3. **Symbol Vocabulary:** a deduplicated JSON list of allowed literal marks plus observed shapes, roles and source image numbers. Entries require supporting excerpts in the same image transcription. Unsupported or emoji marks are omitted. This is model evidence, not human verification; inspect `GET /style` for transcription mistakes. No evidence means an empty list and plain prose. Both normal generation and model comparisons receive: `Use only these exact symbols when relevant: [list]. Do not invent new symbols.` No generic replacements or emoji. This is a prompt constraint, not a guarantee of model compliance.

### Optional local Notion export

Install the dependencies in `requirements.txt` (including `notion-client`). `.env.example` contains blank placeholders. Set `NOTION_API_TOKEN` and `NOTION_DATABASE_ID` (the original database UUID, not the view ID) in the backend process environment before startup. The older `NOTION_API_KEY` name is accepted only when `NOTION_API_TOKEN` is unset or blank. The template is not auto-loaded. **Never share the real API key in chat or commit it.** Share a single-data-source database with the integration; grant Read content and, for pushes, Insert content. Keep this single-user server private. Both routes require a direct loopback request on localhost, not a public deployment or proxy; browser calls must be same-origin. Use the local FastAPI docs to try them.

- `POST /notion/test-connection`: reads database and data-source metadata and identifies the title property. No page is created. Success means readable, not proven write access.
- `POST /notion/push/{note_id}`: reads one existing SQLite note and creates one new Notion page. Returns `page_id` and `url`. Repeating a push creates another page. Verify the destination before retrying after a timeout.
- Markdown headings, short standalone labels ending in a colon, bold title lines, bulleted and numbered lists, one nested list level, paragraphs and code fences become native blocks. Optional `notes.diagram` Mermaid source (raw or fenced) and inline Mermaid fences use Notion code blocks with `language: mermaid`. Duplicate column content is suppressed. Select Preview or Split in Notion if the client shows source; the API does not set the view. Databases without that column need no migration. Only the selected note and diagram are sent, not sample images or embeddings.
- Missing configuration or SDK: 503 for Notion only. Other errors: 403 nonlocal caller, 404 missing note, 409 unsuitable database, 413 note exceeds a single request, 502 Notion request failure. Exports are never automatic.

Similarity-based note retrieval (additive to `style_guide.txt`): before generating a new note for a finalized topic, `backend/main.py` embeds the topic text via `get_embedding()` and queries the SQLite `notes` table (`retrieve_similar_notes()`) for up to `NOTE_RETRIEVAL_TOP_K = 5` (top 3–5) existing notes whose stored embedding has cosine similarity `>= NOTE_RETRIEVAL_SIMILARITY_THRESHOLD` (`0.25`).
- If similar notes are found, they are passed into the prompt (`"Here's how I've written about related topics before: [retrieved notes]. Continue in that voice, and avoid repeating what's already covered — add new information instead."`) instead of the static 2 examples, while keeping `style_guide.txt` in the prompt.
- Fallback behavior: if no existing notes meet the `0.25` similarity threshold (e.g., for the very first notes or unrelated topics), generation uses up to two real examples from `sample_notes/`. Without any, the visual profile stands alone. No fabricated examples are inserted.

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
