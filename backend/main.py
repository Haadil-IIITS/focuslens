import os
import asyncio
import base64
import datetime
import json
import math
import requests
import sqlite3
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------------------------------------------------
# Directories & constants
# ----------------------------------------------------------------------
SAMPLE_NOTES_DIR = "sample_notes"
STYLE_GUIDE_PATH = "style_guide.txt"
DB_PATH = "notes.db"

SIMILARITY_THRESHOLD = 0.85   # cosine similarity threshold for topic merging
NOTE_RETRIEVAL_SIMILARITY_THRESHOLD = 0.25  # minimum cosine similarity to retrieve related past notes
NOTE_RETRIEVAL_TOP_K = 5     # retrieve top 3-5 similar notes from SQLite
MIN_DWELL_SECONDS    = 20     # minimum dwell time before a topic can be finalized

# Audio capture directory
AUDIO_CAPTURES_DIR = "audio_captures"

# Transcription engine preference: try faster-whisper first, then fallback Whisper API
USE_FASTER_WHISPER = True  # set False if faster-whisper not available or too slow

# ----------------------------------------------------------------------
# Embedding & LLM model selection
# ----------------------------------------------------------------------
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY", "")
GOOGLE_AI_API_KEY = os.getenv("GOOGLE_AI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
GEMINI_IMAGE_MODEL = os.getenv("GEMINI_IMAGE_MODEL", "gemini-2.5-flash-image")
GEMINI_IMAGE_API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_IMAGE_MODEL}:generateContent"
ILLUSTRATIONS_DIR = "illustrations"
TEST_ILLUSTRATIONS_DIR = "test_illustrations"
TEST_ILLUSTRATION_STYLE = (
    "Simple, minimal black-and-white line sketch, hand-drawn aesthetic, "
    "matching handwritten study notes — not photorealistic, not glossy, "
    "not a typical AI-generated look. Clean lines only."
)
ILLUSTRATION_STYLE_SUFFIX = (
    "simple, minimal black-and-white line sketch, hand-drawn aesthetic, "
    "matching handwritten study notes — not a photorealistic or glossy AI-generated look."
)

AVAILABLE_WRITING_MODELS = (
    "nemotron-3.5-lightning-free",
    "glyph-cluster",
    "beam-contributor",
)
WRITING_MODEL = os.getenv("WRITING_MODEL", "glyph-cluster")
WRITING_API_URL = os.getenv("WRITING_API_URL", "https://api.glyph-cluster.com/v1/chat/completions")

# 1) Try local Ollama nomic-embed-text first.
OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"
OLLAMA_EMBED_MODEL = "nomic-embed-text"

# 2) Fallback to Glyph‑Cluster API (which provides an embeddings endpoint).
GLYPH_EMBED_URL = "https://api.glyph-cluster.com/v1/embeddings"
GLYPH_API_KEY = os.getenv("GLYPH_API_KEY", "")  # set env var if you have a key


def call_llm(
    prompt: str,
    image_path: str | None = None,
    image_paths: list[str] | None = None,
    audio_b64: str | None = None,
) -> str:
    """Call Gemini (via GOOGLE_API_KEY) first, falling back to Glyph-Cluster if configured."""
    all_images: list[str] = []
    if image_path:
        all_images.append(image_path)
    if image_paths:
        all_images.extend(image_paths)

    if GOOGLE_API_KEY:
        parts: list[dict] = [{"text": prompt}]
        for img_p in all_images:
            if img_p and os.path.exists(img_p):
                with open(img_p, "rb") as f:
                    b64_img = base64.b64encode(f.read()).decode("utf-8")
                ext = Path(img_p).suffix.lower().lstrip(".") or "jpeg"
                mime = "image/jpeg" if ext in {"jpg", "jpeg"} else f"image/{ext}"
                parts.append({"inlineData": {"mimeType": mime, "data": b64_img}})
        if audio_b64:
            parts.append({"inlineData": {"mimeType": "audio/webm", "data": audio_b64}})
        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": {"temperature": 0.2},
        }
        try:
            resp = requests.post(f"{GEMINI_API_URL}?key={GOOGLE_API_KEY}", json=payload, timeout=45)
            if resp.status_code == 200:
                candidates = resp.json().get("candidates", [])
                if candidates:
                    text_parts = [
                        p.get("text", "")
                        for p in candidates[0].get("content", {}).get("parts", [])
                        if p.get("text")
                    ]
                    if text_parts:
                        return "\n".join(text_parts).strip()
            else:
                print(f"Gemini API error {resp.status_code}: {resp.text[:300]}")
        except Exception as e:
            print(f"Gemini API request failed: {e}")

    if GLYPH_API_KEY:
        content: list[dict] | str = prompt
        if all_images:
            content = [{"type": "text", "text": prompt}]
            for img_p in all_images:
                if img_p and os.path.exists(img_p):
                    with open(img_p, "rb") as f:
                        b64_img = base64.b64encode(f.read()).decode("utf-8")
                    ext = Path(img_p).suffix.lower().lstrip(".") or "jpeg"
                    mime = "jpeg" if ext == "jpg" else ext
                    content.append({"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{b64_img}"}})
        payload = {"model": VISION_MODEL, "messages": [{"role": "user", "content": content}], "temperature": 0}
        headers = {"Authorization": f"Bearer {GLYPH_API_KEY}"}
        resp = requests.post(VISION_ANALYSIS_API, json=payload, headers=headers, timeout=30)
        if resp.status_code == 200:
            return resp.json().get("choices", [{}])[0].get("message", {}).get("content", "").strip()
        raise RuntimeError(f"Glyph API error {resp.status_code}: {resp.text[:200]}")

    raise RuntimeError("No working LLM API configured (set GOOGLE_API_KEY or GLYPH_API_KEY).")


def call_writing_model(
    prompt: str,
    model_name: str | None = None,
    image_paths: list[str] | None = None,
) -> str:
    """Call the configured note-writing model (separate from vision/audio analysis)."""
    selected_model = model_name or WRITING_MODEL
    if GLYPH_API_KEY:
        content: list[dict] | str = prompt
        if image_paths:
            content = [{"type": "text", "text": prompt}]
            for img_p in image_paths:
                if img_p and os.path.exists(img_p):
                    with open(img_p, "rb") as f:
                        b64_img = base64.b64encode(f.read()).decode("utf-8")
                    ext = Path(img_p).suffix.lower().lstrip(".") or "jpeg"
                    mime = "jpeg" if ext == "jpg" else ext
                    content.append({"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{b64_img}"}})
        payload = {"model": selected_model, "messages": [{"role": "user", "content": content}], "temperature": 0.2}
        headers = {"Authorization": f"Bearer {GLYPH_API_KEY}"}
        try:
            resp = requests.post(WRITING_API_URL, json=payload, headers=headers, timeout=30)
            if resp.status_code == 200:
                return resp.json().get("choices", [{}])[0].get("message", {}).get("content", "").strip()
            print(f"Writing model '{selected_model}' error {resp.status_code}: {resp.text[:200]}")
        except Exception as e:
            print(f"Writing model '{selected_model}' request failed: {e}")

    # Fallback to Gemini if the OpenAI-compatible writing endpoint is not configured/reachable
    return call_llm(prompt, image_paths=image_paths)


def _local_hashed_embedding(text: str, dim: int = 768) -> list[float]:
    """Fast deterministic local embedding using word & character trigram hashing."""
    import hashlib
    vec = [0.0] * dim
    norm_text = " ".join((text or "").lower().split())
    if not norm_text:
        return vec
    tokens = norm_text.split()
    features = list(tokens)
    for i in range(max(0, len(norm_text) - 2)):
        features.append(norm_text[i : i + 3])
    for feat in features:
        h = int(hashlib.md5(feat.encode("utf-8")).hexdigest(), 16)
        vec[h % dim] += 1.0
    mag = math.sqrt(sum(x * x for x in vec))
    if mag > 0:
        vec = [x / mag for x in vec]
    return vec


def get_embedding(topic: str) -> list[float]:
    """Return an embedding vector for *topic* using Ollama, Glyph, or local hashed embedding."""
    if GLYPH_API_KEY:
        try:
            payload = {"input": topic, "model": "glyph-embed"}
            headers = {"Authorization": f"Bearer {GLYPH_API_KEY}"}
            resp = requests.post(GLYPH_EMBED_URL, json=payload, headers=headers, timeout=5)
            if resp.status_code == 200:
                emb = resp.json().get("embedding")
                if emb:
                    return emb
        except Exception:
            pass

    return _local_hashed_embedding(topic)

# ----------------------------------------------------------------------
# In‑memory topic buffer
# ----------------------------------------------------------------------
active_topic = None  # dict: {topic: str, embedding: list[float], first_seen: datetime, last_seen: datetime}

# Rolling last‑5 classifications for nudge logic
# Latest transcript from audio capture (best‑effort)
latest_transcript = None  # str or None
transcript_history = []  # rolling recent transcripts so fast speech is not lost
latest_analysis = None  # dict or None
current_playback_speed = 1.0
classification_history = []  # list of "studying"|"distracted"|"neutral", max len 5
HANDWRITING_SAMPLES_DIR = "sample_handwriting"

def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("Embedding dimensions must match")
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(y * y for y in b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)

# ----------------------------------------------------------------------
# Load notes from sample_notes folder
# ----------------------------------------------------------------------
def load_sample_notes(sample_dir: str) -> list[str]:
    """Read all .txt files under sample_dir and return their contents as a list of strings."""
    notes = []
    if not os.path.isdir(sample_dir):
        return notes
    for fname in sorted(os.listdir(sample_dir)):
        if fname.endswith(".txt"):
            path = os.path.join(sample_dir, fname)
            try:
                with open(path, "r", encoding="utf-8") as f:
                    notes.append(f.read().strip())
            except Exception:
                pass
    return notes

def load_handwriting_images(limit: int = 20) -> list[str]:
    """Return paths of stored handwriting images under HANDWRITING_SAMPLES_DIR."""
    if not os.path.isdir(HANDWRITING_SAMPLES_DIR):
        return []
    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
    paths = []
    for fname in sorted(os.listdir(HANDWRITING_SAMPLES_DIR)):
        if Path(fname).suffix.lower() in exts:
            paths.append(os.path.join(HANDWRITING_SAMPLES_DIR, fname))
        if len(paths) >= limit:
            break
    return paths


def reanalyze_stored_handwriting() -> str:
    """Re-transcribe all stored handwriting images and regenerate the style guide."""
    os.makedirs(SAMPLE_NOTES_DIR, exist_ok=True)
    for fname in os.listdir(SAMPLE_NOTES_DIR):
        fpath = os.path.join(SAMPLE_NOTES_DIR, fname)
        if fname.endswith(".txt") and os.path.isfile(fpath):
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    txt = f.read()
                if txt.startswith("[Uploaded handwritten sample:"):
                    os.remove(fpath)
            except Exception:
                pass

    images = load_handwriting_images(limit=20)
    for idx, img_path in enumerate(images):
        stem = Path(img_path).stem
        existing = [
            fn for fn in os.listdir(SAMPLE_NOTES_DIR)
            if fn.startswith(f"{stem}_") and fn.endswith(".txt")
        ]
        if not existing:
            extracted = extract_handwriting_from_image(img_path)
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            txt_path = os.path.join(SAMPLE_NOTES_DIR, f"{stem}_{stamp}_{idx + 1}.txt")
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(extracted)

    if os.path.exists(STYLE_GUIDE_PATH):
        os.remove(STYLE_GUIDE_PATH)
    return ensure_style_guide()


# ----------------------------------------------------------------------
# Generate style guide from sample notes using the LLM
# ----------------------------------------------------------------------
def generate_style_guide(notes: list[str]) -> str:
    """Ask the LLM to produce a style guide with a CONDITIONAL language-mix mapping from actual samples."""
    sample_text = "\n---\n".join(notes[:20])
    ref_images = load_handwriting_images(limit=5)
    prompt = f"""You are analysing the user's own handwritten/typed study notes (shown in the attached photos and transcriptions below) to build an exact style guide.

IMPORTANT: Do NOT assume a single fixed English/Hindi language mix for all topics. Instead, inspect EACH sample individually and classify its language mix as one of:
- pure English
- light Hindi mixing
- heavy Hinglish

Then derive a **Conditional Language-Mix Mapping** describing which kinds of topics/notes get which language mix based strictly on what the actual samples show (for example: whether technical/academic topics are pure English with shorthand symbols, while conceptual/casual explanations mix Hindi words/phrases). If there are not enough varied samples to detect a clear pattern, explicitly state: "Insufficient sample variety — default to matching the primary language of the finalized topic's description/transcript."

Include these sections:
1. **Per-Sample Language Mix Classification:** brief bullet per sample (`Sample N: <topic type> -> <pure English | light Hindi mixing | heavy Hinglish>`).
2. **Conditional Language-Mix Mapping:** clear conditional rule based on the observed samples (not an assumption).
3. **Exact layout & structure:** headings, underlines, numbered lists, dashes, indentation, boxes, arrows, flowcharts.
4. **Sentence style & length:** short fragments, full sentences, definitions, examples.
5. **Common abbreviations, symbols, and emphasis markers:** exact marks used.
6. **Tone:** academic, concise, casual, etc.

Transcribed samples:
{sample_text}

Return **only** the concise style guide as bullet points under those sections, no extra commentary.
"""
    return call_llm(prompt, image_paths=ref_images)


def infer_local_style_guide(notes: list[str]) -> str:
    """Fallback heuristic style analyzer when the external LLM API is unavailable."""
    combined = "\n".join(notes).strip()
    lines = [ln.strip() for ln in combined.splitlines() if ln.strip()]
    bullet_lines = sum(1 for ln in lines if ln.startswith(("-", "*", "•")) or (len(ln) > 2 and ln[0].isdigit() and ln[1] in ".)"))
    fmt = "bullet points / structured shorthand" if bullet_lines >= max(1, len(lines) // 3) else "short prose paragraphs"
    has_arrows = "->" in combined or "=>" in combined or "→" in combined
    abbrevs = [w for w in ("e.g.", "i.e.", "etc.", "vs", "w/", "b/c", "imp", "def", "ex:") if w in combined.lower()]
    if has_arrows:
        abbrevs.append("arrows (-> / →)")
    abbrev_str = ", ".join(abbrevs) if abbrevs else "concise phrasing"
    return (
        "Style guide (extracted from uploaded user samples):\n"
        "- Conditional Language-Mix Mapping: Insufficient sample variety (local heuristic) — "
        "default to matching the primary language of the finalized topic's description/transcript "
        "(pure English for English-only technical content; mixed Hinglish when casual/Hindi phrasing appears in the source).\n"
        f"- Format: {fmt}\n"
        "- Tone: personal study notes, direct and clear\n"
        f"- Shorthand & markers: {abbrev_str}\n"
        f"- Sample excerpt: {combined[:180].replace(chr(10), ' ')}"
    )


def extract_handwriting_from_image(image_path: str) -> str:
    """Use the vision LLM to transcribe handwriting and describe its note-taking style."""
    prompt = (
        "Transcribe the handwritten notes in this image accurately, preserving bullets, "
        "headings, numbering, abbreviations, and language mix. Then add a 2-line summary "
        "of the writing style (tone, formatting, shorthand)."
    )
    try:
        content = call_llm(prompt, image_path=image_path)
        if content:
            return content
    except Exception as e:
        print(f"Handwriting extraction failed: {e}")
    return (
        f"[Uploaded handwritten sample: {os.path.basename(image_path)}]\n"
        "- Format: handwritten bullet points and concise study cues\n"
        "- Style: personal handwritten notes"
    )

# ----------------------------------------------------------------------
# Cache style guide to disk
# ----------------------------------------------------------------------
def ensure_style_guide() -> str:
    """Return the cached style guide, generating it if needed."""
    if os.path.exists(STYLE_GUIDE_PATH):
        with open(STYLE_GUIDE_PATH, "r", encoding="utf-8") as f:
            return f.read()
    # No cached guide – generate from sample notes
    notes = load_sample_notes(SAMPLE_NOTES_DIR)
    if not notes:
        # Fallback generic guide if no notes available
        guide = """Style guide:
- Conditional Language-Mix Mapping: Insufficient sample variety — default to matching the primary language of the finalized topic's description/transcript (pure English if the lecture/text is English, mixed Hinglish if casual/Hindi phrases appear in the source).
- Tone: concise personal study notes
- Format: bullet points
- Abbreviations: none defined
"""
        with open(STYLE_GUIDE_PATH, "w", encoding="utf-8") as f:
            f.write(guide)
        return guide
    try:
        guide = generate_style_guide(notes)
    except Exception as e:
        print(f"LLM style guide generation failed, using local heuristic: {e}")
        guide = infer_local_style_guide(notes)
    with open(STYLE_GUIDE_PATH, "w", encoding="utf-8") as f:
        f.write(guide)
    return guide

# ----------------------------------------------------------------------
# SQLite helpers
# ----------------------------------------------------------------------
def init_db():
    """Create the notes table if it does not exist, and ensure feedback columns exist."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            topic TEXT,
            content TEXT,
            created_at TEXT,
            embedding TEXT,
            was_edited INTEGER DEFAULT 0,
            updated_at TEXT,
            illustration_path TEXT
        )
        """
    )
    cur.execute("PRAGMA table_info(notes)")
    cols = {row[1] for row in cur.fetchall()}
    if "was_edited" not in cols:
        cur.execute("ALTER TABLE notes ADD COLUMN was_edited INTEGER DEFAULT 0")
    if "updated_at" not in cols:
        cur.execute("ALTER TABLE notes ADD COLUMN updated_at TEXT")
    if "illustration_path" not in cols:
        cur.execute("ALTER TABLE notes ADD COLUMN illustration_path TEXT")
    conn.commit()
    conn.close()


def regenerate_style_guide() -> dict:
    """Pull up to 10 most recently edited notes + 5-10 sample_notes/ files and overwrite style_guide.txt."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        SELECT topic, content
        FROM notes
        WHERE was_edited = 1
        ORDER BY COALESCE(updated_at, created_at) DESC
        LIMIT 10
        """
    )
    edited_rows = cur.fetchall()
    conn.close()

    edited_notes = [
        f"[Edited note - {topic}]\n{content}" if topic else content
        for topic, content in edited_rows
        if content
    ]
    sample_notes = [
        n for n in load_sample_notes(SAMPLE_NOTES_DIR)
        if not n.startswith("[Uploaded handwritten sample:")
    ][:10]

    combined = edited_notes + sample_notes
    if not combined:
        guide = ensure_style_guide()
    else:
        try:
            guide = generate_style_guide(combined)
        except Exception as e:
            print(f"LLM style guide regeneration failed, using local heuristic: {e}")
            guide = infer_local_style_guide(combined)
        with open(STYLE_GUIDE_PATH, "w", encoding="utf-8") as f:
            f.write(guide)

    return {
        "style_guide": guide,
        "edited_notes_used": len(edited_notes),
        "sample_notes_used": len(sample_notes),
    }

def save_note(
    topic: str,
    content: str,
    embedding: list[float],
    illustration_path: str | None = None,
):
    """Insert a styled note into the SQLite database."""
    emb_json = json.dumps(embedding)
    created = datetime.datetime.utcnow().isoformat()
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO notes (topic, content, created_at, embedding, illustration_path) VALUES (?, ?, ?, ?, ?)",
        (topic, content, created, emb_json, illustration_path),
    )
    conn.commit()
    conn.close()


def generate_illustration(prompt_text: str) -> bytes:
    """Call Google AI Studio's Gemini image generation API using GOOGLE_AI_API_KEY and return image bytes."""
    api_key = os.environ.get("GOOGLE_AI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GOOGLE_AI_API_KEY environment variable is not set. "
            "Export GOOGLE_AI_API_KEY before calling generate_illustration()."
        )
    if not (prompt_text or "").strip():
        raise ValueError("prompt_text must not be empty.")

    payload = {
        "contents": [{"parts": [{"text": prompt_text.strip()}]}],
        "generationConfig": {"responseModalities": ["IMAGE"]},
    }
    resp = requests.post(
        f"{GEMINI_IMAGE_API_URL}?key={api_key}",
        json=payload,
        timeout=60,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Gemini image API error {resp.status_code}: {resp.text[:400]}")

    candidates = resp.json().get("candidates", [])
    for cand in candidates:
        for part in cand.get("content", {}).get("parts", []):
            inline = part.get("inlineData") or part.get("inline_data")
            if inline and inline.get("data"):
                return base64.b64decode(inline["data"])

    raise RuntimeError(f"Gemini image API returned no image data: {resp.text[:400]}")


def _decide_visual_and_generate_illustration(topic: str, note_content: str) -> str | None:
    """Optionally generate a hand-drawn style sketch via Gemini when visually helpful.

    Reuses the same visual-suitability decision as Mermaid diagrams:
    - 'none': purely narrative/abstract topic -> skip
    - 'mermaid': exact structural relationships -> skip image generation
    - 'illustration': conceptual/visual diagram -> generate via Gemini image API

    Returns the served URL path (e.g. '/illustrations/...') or None on skip/missing key/error.
    """
    if not GOOGLE_AI_API_KEY:
        return None

    decision_prompt = f"""Decide whether the following study note genuinely benefits from a visual diagram/sketch.

Topic: {topic}
Note:
{note_content}

Rules:
- Choose "none" for purely narrative/conversational topics with nothing concrete to draw.
- Choose "mermaid" when exact structural relationships/flowcharts are best represented as text-based Mermaid syntax.
- Choose "illustration" when a simple labeled hand-drawn conceptual sketch or visual diagram would meaningfully help explain the topic.

Return **only** a JSON object with keys:
- "choice": "none" | "mermaid" | "illustration"
- "prompt": short visual description of the diagram/sketch (empty string if choice is not "illustration").
No markdown fences, no extra commentary.
"""
    try:
        raw = call_llm(decision_prompt)
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        decision = json.loads(cleaned, strict=False)
        if decision.get("choice") != "illustration":
            return None
        base_prompt = (decision.get("prompt") or "").strip()
        if not base_prompt:
            return None
    except Exception as e:
        print(f"Illustration decision failed for '{topic}': {e}")
        return None

    full_prompt = f"{base_prompt}. Style: {ILLUSTRATION_STYLE_SUFFIX}"
    payload = {
        "contents": [{"parts": [{"text": full_prompt}]}],
        "generationConfig": {"responseModalities": ["IMAGE"]},
    }
    try:
        resp = requests.post(
            f"{GEMINI_IMAGE_API_URL}?key={GOOGLE_AI_API_KEY}",
            json=payload,
            timeout=45,
        )
        if resp.status_code != 200:
            print(f"Gemini image API error {resp.status_code}: {resp.text[:300]}")
            return None
        candidates = resp.json().get("candidates", [])
        for cand in candidates:
            for part in cand.get("content", {}).get("parts", []):
                inline = part.get("inlineData") or part.get("inline_data")
                if not inline or not inline.get("data"):
                    continue
                mime = inline.get("mimeType") or inline.get("mime_type") or "image/png"
                ext = "jpg" if "jpeg" in mime or "jpg" in mime else "png"
                img_bytes = base64.b64decode(inline["data"])
                os.makedirs(ILLUSTRATIONS_DIR, exist_ok=True)
                stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                fname = f"illustration_{stamp}.{ext}"
                out_path = os.path.join(ILLUSTRATIONS_DIR, fname)
                with open(out_path, "wb") as f:
                    f.write(img_bytes)
                return f"/illustrations/{fname}"
    except Exception as e:
        print(f"Illustration generation failed for '{topic}': {e}")
    return None


def retrieve_similar_notes(
    topic_embedding: list[float],
    top_k: int = NOTE_RETRIEVAL_TOP_K,
    min_similarity: float = NOTE_RETRIEVAL_SIMILARITY_THRESHOLD,
) -> list[dict]:
    """Query SQLite notes and return up to top_k notes with highest cosine similarity >= min_similarity."""
    if not topic_embedding or not any(topic_embedding):
        return []
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT id, topic, content, created_at, embedding FROM notes ORDER BY created_at DESC")
    rows = cur.fetchall()
    conn.close()

    scored: list[dict] = []
    for note_id, topic, content, created_at, emb_json in rows:
        if not emb_json:
            continue
        try:
            note_emb = json.loads(emb_json)
            if not isinstance(note_emb, list) or len(note_emb) != len(topic_embedding):
                continue
            if not any(note_emb):
                continue
            sim = cosine_similarity(topic_embedding, note_emb)
        except Exception:
            continue
        if sim >= min_similarity:
            scored.append(
                {
                    "id": note_id,
                    "topic": topic,
                    "content": content,
                    "created_at": created_at,
                    "similarity": sim,
                }
            )
    scored.sort(key=lambda item: item["similarity"], reverse=True)
    return scored[:top_k]

# ----------------------------------------------------------------------
# Audio transcription
# ----------------------------------------------------------------------
try:
    import faster_whisper
    WHISPER_AVAILABLE = True
    WHISPER_MODEL = "tiny"  # fastest option; change as needed
except Exception:
    WHISPER_AVAILABLE = False
    WHISPER_MODEL = None

def transcribe_audio_base64(audio_b64: str) -> str | None:
    """Transcribe a base64-encoded audio chunk.
    Tries faster‑whisper first, then falls back to a Whisper‑compatible API.
    Returns the detected text or None on failure.
    """
    # Decode the audio
    try:
        import base64 as _b64
        audio_data = _b64.b64decode(audio_b64)
    except Exception:
        return None

    # If faster-whisper is available and enabled, use it
    if WHISPER_AVAILABLE and USE_FASTER_WHISPER:
        try:
            import tempfile
            import os
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(audio_data)
                tmp_path = tmp.name
            segments = []
            try:
                from faster_whisper import WhisperModel
                model = WhisperModel(WHISPER_MODEL, device="cpu")
                for seg in model.transcribe(tmp_path, language="en"):
                    segments.append(seg.text)
            finally:
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass
            return " ".join(segments).strip() or None
        except Exception as e:
            print(f"faster-whisper transcription failed: {e}")

    # Fallback: use Gemini multimodal audio transcription if GOOGLE_API_KEY is available
    if GOOGLE_API_KEY:
        try:
            text = call_llm(
                "Transcribe the spoken audio in this clip concisely. Return only the spoken text, or empty string if silent.",
                audio_b64=audio_b64,
            )
            if text:
                return text.strip()
        except Exception as e:
            print(f"Gemini audio transcription failed: {e}")

    # Fallback: use Glyph‑Cluster API (which supports audio transcription)
    if GLYPH_API_KEY:
        try:
            payload = {
                "model": "glyph-whisper",  # hypothetical audio model
                "input": audio_b64,
                "language": "en",
            }
            headers = {"Authorization": f"Bearer {GLYPH_API_KEY}"}
            resp = requests.post(
                "https://api.glyph-cluster.com/v1/transcribe", json=payload, headers=headers, timeout=30
            )
            if resp.status_code == 200:
                data = resp.json()
                text = data.get("text", "")
                if text:
                    return text.strip()
        except Exception as e:
            print(f"Glyph‑Cluster transcription fallback failed: {e}")

    # Last resort: return None (no transcription available)
    return None

# ----------------------------------------------------------------------
# Vision analysis (Glyph‑Cluster API)
# ----------------------------------------------------------------------
VISION_ANALYSIS_API = "https://api.glyph-cluster.com/v1/chat/completions"
VISION_MODEL = "glyph-cluster"

VISION_PROMPT = """You are an assistant for a focus-note taking app. Look at the provided image (a shared lecture video, screen, slide, code editor, or study session) and answer the following:

1. Give a concise, information-rich description (1-2 sentences) of what is shown: slide titles, bullet points, diagrams, formulas, code, or lecturer activity.
2. Determine the user's current state: "studying" (watching a lecture, reading, coding, viewing slides/diagrams), "distracted" (social media, games, unrelated entertainment), or "neutral".
3. Extract the specific study/lecture topic as a short phrase (e.g., "LSTM Architecture", "Gradient Descent", "Python Decorators"); if unclear, set topic to null.

Return **only** a JSON object with the keys: "description", "state", "topic". No surrounding text, no markdown.

Example:
{
  "description": "A lecture slide explaining LSTM memory cell and forget gate equations.",
  "state": "studying",
  "topic": "LSTM Architecture"
}
"""

def analyze_image(image_path: str) -> dict:
    """Send an image to the vision LLM (Gemini or Glyph) and return parsed JSON."""
    try:
        content = call_llm(VISION_PROMPT, image_path=image_path)
    except Exception as e:
        print(f"Vision API request failed: {e}")
        return {"description": "", "state": "neutral", "topic": None}
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        parsed = json.loads(cleaned, strict=False)
    except json.JSONDecodeError:
        parsed = {"description": cleaned, "state": "neutral", "topic": None}
    return parsed

# ----------------------------------------------------------------------
# FastAPI routes
# ----------------------------------------------------------------------
@app.get("/health")
async def health():
    return {"status": "ok"}


@app.on_event("startup")
async def startup_event():
    init_db()


@app.get("/status")
async def status():
    distracted_count = sum(1 for s in classification_history if s == "distracted")
    nudge = distracted_count >= 3
    dwell_seconds = 0
    current_topic = None
    if active_topic is not None:
        current_topic = active_topic.get("topic")
        dwell_seconds = int((datetime.datetime.now() - active_topic["first_seen"]).total_seconds())
    return {
        "distracted_count": distracted_count,
        "nudge": nudge,
        "active_topic": current_topic,
        "active_dwell_seconds": dwell_seconds,
        "min_dwell_seconds": round(max(2.0, 6.0 / max(0.5, current_playback_speed)), 1),
        "playback_speed": current_playback_speed,
        "latest_analysis": latest_analysis,
    }


@app.get("/style")
async def get_style():
    """Return the active style guide and uploaded sample filenames."""
    guide = await asyncio.to_thread(ensure_style_guide)
    text_samples = sorted(os.listdir(SAMPLE_NOTES_DIR)) if os.path.isdir(SAMPLE_NOTES_DIR) else []
    image_samples = sorted(os.listdir(HANDWRITING_SAMPLES_DIR)) if os.path.isdir(HANDWRITING_SAMPLES_DIR) else []
    return {
        "style_guide": guide,
        "samples": text_samples + image_samples,
        "image_samples": image_samples,
        "photo_count": len(image_samples),
        "max_photos": 20,
    }


@app.post("/reanalyze-style")
async def reanalyze_style():
    """Re-analyze all stored handwriting images and regenerate the style guide."""
    guide = await asyncio.to_thread(reanalyze_stored_handwriting)
    text_samples = sorted(os.listdir(SAMPLE_NOTES_DIR)) if os.path.isdir(SAMPLE_NOTES_DIR) else []
    image_samples = sorted(os.listdir(HANDWRITING_SAMPLES_DIR)) if os.path.isdir(HANDWRITING_SAMPLES_DIR) else []
    return {
        "status": "ok",
        "style_guide": guide,
        "samples": text_samples + image_samples,
        "image_samples": image_samples,
        "photo_count": len(image_samples),
        "max_photos": 20,
    }


@app.post("/upload-style")
async def upload_style(request: Request):
    """Upload up to 20 handwriting images or text samples and regenerate the style guide."""
    data = await request.json()
    files = data.get("files") or []
    if not files and (data.get("content_base64") or data.get("filename")):
        files = [{"filename": data.get("filename", ""), "content_base64": data.get("content_base64", "")}]
    sample_text = (data.get("text") or "").strip()

    if len(files) > 20:
        return {"status": "error", "message": "Maximum 20 photos/files can be uploaded at once."}

    os.makedirs(SAMPLE_NOTES_DIR, exist_ok=True)
    os.makedirs(HANDWRITING_SAMPLES_DIR, exist_ok=True)

    existing_images = (
        [f for f in os.listdir(HANDWRITING_SAMPLES_DIR) if not f.startswith(".")]
        if os.path.isdir(HANDWRITING_SAMPLES_DIR)
        else []
    )
    incoming_images = sum(
        1 for item in files
        if Path(os.path.basename(item.get("filename") or "")).suffix.lower() not in {".txt", ".md"}
        and "text/" not in (item.get("content_base64") or "")[:40]
    )
    if len(existing_images) + incoming_images > 20:
        remaining = max(0, 20 - len(existing_images))
        return {
            "status": "error",
            "message": f"Max 20 handwriting photos allowed ({len(existing_images)} already saved, {remaining} slots left).",
        }

    saved_files = []
    extracted_preview = ""

    for idx, item in enumerate(files):
        filename = os.path.basename(item.get("filename", "") or "").strip()
        content_base64 = item.get("content_base64", "")
        if not content_base64:
            continue
        if content_base64.startswith("data:"):
            header, b64_body = content_base64.split(",", 1)
        else:
            header, b64_body = "", content_base64
        raw_bytes = base64.b64decode(b64_body)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = filename or f"sample_{stamp}_{idx + 1}.png"
        ext = Path(safe_name).suffix.lower()

        if ext in {".txt", ".md"} or "text/" in header:
            out_name = safe_name if safe_name.endswith(".txt") else f"{Path(safe_name).stem}.txt"
            out_path = os.path.join(SAMPLE_NOTES_DIR, out_name)
            decoded_text = raw_bytes.decode("utf-8", errors="replace").strip()
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(decoded_text)
            saved_files.append(out_name)
            if not extracted_preview:
                extracted_preview = decoded_text[:400]
        else:
            img_path = os.path.join(HANDWRITING_SAMPLES_DIR, safe_name)
            with open(img_path, "wb") as f:
                f.write(raw_bytes)
            saved_files.append(safe_name)
            extracted = await asyncio.to_thread(extract_handwriting_from_image, img_path)
            txt_name = f"{Path(safe_name).stem}_{stamp}_{idx + 1}.txt"
            txt_path = os.path.join(SAMPLE_NOTES_DIR, txt_name)
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(extracted)
            if not extracted_preview:
                extracted_preview = extracted[:400]

    if sample_text:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        txt_name = f"pasted_style_{stamp}.txt"
        txt_path = os.path.join(SAMPLE_NOTES_DIR, txt_name)
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(sample_text)
        saved_files.append(txt_name)
        if not extracted_preview:
            extracted_preview = sample_text[:400]

    if not saved_files:
        return {"status": "error", "message": "No sample file or text provided."}

    if os.path.exists(STYLE_GUIDE_PATH):
        os.remove(STYLE_GUIDE_PATH)
    guide = await asyncio.to_thread(ensure_style_guide)

    text_samples = sorted(os.listdir(SAMPLE_NOTES_DIR)) if os.path.isdir(SAMPLE_NOTES_DIR) else []
    image_samples = sorted(os.listdir(HANDWRITING_SAMPLES_DIR)) if os.path.isdir(HANDWRITING_SAMPLES_DIR) else []
    return {
        "status": "ok",
        "saved": saved_files,
        "extracted_preview": extracted_preview,
        "style_guide": guide,
        "samples": text_samples + image_samples,
        "image_samples": image_samples,
        "photo_count": len(image_samples),
        "max_photos": 20,
    }


@app.get("/notes")
async def list_notes(latest: bool = False):
    """Return all saved notes from SQLite, or only the most recent note when latest=true."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    query = (
        "SELECT id, topic, content, created_at, embedding, COALESCE(was_edited, 0), updated_at, illustration_path "
        "FROM notes ORDER BY created_at DESC"
    )
    if latest:
        query += " LIMIT 1"
    cur.execute(query)
    rows = cur.fetchall()
    conn.close()
    notes = []
    for row in rows:
        note_id, topic, content, created_at, emb_json, was_edited, updated_at, illustration_path = row
        notes.append(
            {
                "id": note_id,
                "topic": topic,
                "content": content,
                "created_at": created_at,
                "updated_at": updated_at,
                "was_edited": bool(was_edited),
                "illustration_path": illustration_path,
                "embedding": json.loads(emb_json) if emb_json else None,
            }
        )
    if latest:
        return {"note": notes[0] if notes else None, "notes": notes}
    return {"notes": notes}


@app.patch("/notes/{note_id}")
async def update_note(note_id: int, request: Request):
    """Edit a generated note's content and mark was_edited = true for style feedback."""
    data = await request.json()
    new_content = (data.get("content") or "").strip()
    if not new_content:
        raise HTTPException(status_code=400, detail="content is required")

    updated_at = datetime.datetime.utcnow().isoformat()
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT id, topic, created_at FROM notes WHERE id = ?", (note_id,))
    row = cur.fetchone()
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Note not found")

    _, topic, created_at = row
    cur.execute(
        "UPDATE notes SET content = ?, was_edited = 1, updated_at = ? WHERE id = ?",
        (new_content, updated_at, note_id),
    )
    conn.commit()
    conn.close()
    return {
        "status": "ok",
        "note": {
            "id": note_id,
            "topic": topic,
            "content": new_content,
            "created_at": created_at,
            "updated_at": updated_at,
            "was_edited": True,
        },
    }


@app.post("/style-guide/refresh")
async def refresh_style_guide():
    """Manually trigger regenerate_style_guide() using edited notes + sample_notes/."""
    result = await asyncio.to_thread(regenerate_style_guide)
    return {"status": "ok", **result}


@app.get("/patterns")
async def patterns():
    """Cluster note embeddings with k-means and summarize each cluster's theme using the LLM."""
    import numpy as np
    from sklearn.cluster import KMeans

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "SELECT id, topic, content, created_at, embedding FROM notes"
    )
    rows = cur.fetchall()
    conn.close()

    if not rows:
        return {"clusters": [], "message": "No notes yet."}

    # Build embedding matrix; skip notes with no embedding
    embeddings = []
    note_data = []
    for row in rows:
        note_id, topic, content, created_at, emb_json = row
        if emb_json:
            try:
                emb = np.array(json.loads(emb_json), dtype=float)
                if emb.size > 0:
                    embeddings.append(emb)
                    note_data.append(
                        {
                            "id": note_id,
                            "topic": topic,
                            "content": content,
                            "created_at": created_at,
                        }
                    )
            except Exception:
                pass

    if not embeddings:
        return {"clusters": [], "message": "No embeddings available for clustering."}

    emb_matrix = np.vstack(embeddings)
    # Use k=min(3, number_of_notes) but at least 1
    k = min(3, len(embeddings))
    k = max(k, 1)
    kmeans = KMeans(n_clusters=k, random_state=42, n_init="auto")
    labels = kmeans.fit_predict(emb_matrix)

    # Build cluster -> list of note dicts
    cluster_notes = {i: [] for i in range(k)}
    for idx, label in enumerate(labels):
        cluster_notes[label].append(note_data[idx])

    # Summarize each cluster's theme using the LLM
    VISION_ANALYSIS_API = "https://api.glyph-cluster.com/v1/chat/completions"
    VISION_MODEL = "glyph-cluster"

    clusters_out = []
    for cluster_id, notes_in_cluster in cluster_notes.items():
        # Combine note contents as context for the LLM
        combined = "\n".join([n["content"] for n in notes_in_cluster[:5]])
        prompt = f"""You are summarizing a cluster of focus-note topics. Based on the following notes (each separated by ---), produce a short theme label (2-5 words) that captures the common topic.

Notes:
{combined}

Theme label:"""
        payload = {
            "model": VISION_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }
        headers = {}
        if GLYPH_API_KEY:
            headers["Authorization"] = f"Bearer {GLYPH_API_KEY}"
        resp = requests.post(VISION_ANALYSIS_API, json=payload, headers=headers, timeout=30)
        if resp.status_code != 200:
            theme = f"Cluster {cluster_id}"
        else:
            content = resp.json().get("choices", [{}])[0].get("message", {}).get("content", "")
            theme = content.strip() or f"Cluster {cluster_id}"

        clusters_out.append(
            {
                "cluster_id": cluster_id,
                "theme": theme,
                "note_count": len(notes_in_cluster),
                "notes": [
                    {"id": n["id"], "topic": n["topic"], "created_at": n["created_at"]}
                    for n in notes_in_cluster
                ],
            }
        )

    return {"clusters": clusters_out}


@app.post("/audio-capture")
async def audio_capture(request: Request):
    """Receive an audio chunk (base64), save it, and attempt transcription."""
    data = await request.json()
    audio_b64 = data.get("audio", "")
    if not audio_b64:
        return {"status": "error", "detail": "no audio data"}
    if audio_b64.startswith("data:"):
        audio_b64 = audio_b64.split(",", 1)[1]

    # Decode and save with timestamp
    try:
        audio_data = base64.b64decode(audio_b64)
    except Exception as e:
        return {"status": "error", "detail": f"bad base64: {e}"}

    os.makedirs(AUDIO_CAPTURES_DIR, exist_ok=True)
    filename = f"audio_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.webm"
    path = os.path.join(AUDIO_CAPTURES_DIR, filename)
    with open(path, "wb") as f:
        f.write(audio_data)

    # Attempt transcription off the event loop so UI requests stay fast
    transcript = await asyncio.to_thread(transcribe_audio_base64, audio_b64)
    if transcript:
        global latest_transcript
        transcript_history.append(transcript)
        if len(transcript_history) > 5:
            transcript_history.pop(0)
        latest_transcript = " ".join(transcript_history)

    return {
        "status": "ok",
        "filename": filename,
        "audio_path": path,
        "transcript": transcript,
        "latest_transcript": latest_transcript,
    }


def _build_note_prompt(
    topic: str,
    style_guide: str,
    analysis: dict,
    transcript: str | None = None,
    topic_embedding: list[float] | None = None,
) -> tuple[str, int]:
    """Build the note-generation prompt using retrieved similar notes (or sample_notes fallback)."""
    emb = topic_embedding if topic_embedding is not None else get_embedding(topic)
    similar_notes = retrieve_similar_notes(emb, top_k=NOTE_RETRIEVAL_TOP_K, min_similarity=NOTE_RETRIEVAL_SIMILARITY_THRESHOLD)

    if similar_notes:
        retrieved_block = "\n---\n".join(
            f"[{n['topic']}] (similarity={n['similarity']:.2f}):\n{n['content']}"
            for n in similar_notes
        )
        examples_section = (
            "Here's how I've written about related topics before:\n"
            f"{retrieved_block}\n"
            "Continue in that voice, and avoid repeating what's already covered — add new information instead."
        )
    else:
        raw_examples = [
            n for n in load_sample_notes(SAMPLE_NOTES_DIR)
            if not n.startswith("[Uploaded handwritten sample:")
        ]
        example_notes = raw_examples[:2]
        if len(example_notes) < 2:
            fallback_defaults = [
                "Remember to drink water every hour.",
                "Take short breaks to stay focused.",
            ]
            example_notes.extend(fallback_defaults[: 2 - len(example_notes)])
        examples_section = (
            "Two example notes from the user:\n"
            f"{example_notes[0]}\n\n{example_notes[1]}"
        )

    context_lines = []
    if analysis.get("description"):
        context_lines.append(f"Visual observation: {analysis['description']}")
    if transcript:
        context_lines.append(f"Spoken audio transcript: {transcript}")
    context_block = "\n".join(context_lines) if context_lines else "No extra context."

    prompt = f"""You are writing study notes for the user on the topic "{topic}".
CRITICAL: Strictly imitate the user's exact writing style shown in the style guide, attached handwriting reference photos, and examples below.

CONDITIONAL LANGUAGE MIXING (decide BEFORE writing):
1. First classify the current topic's nature (e.g., technical/academic/math-heavy vs conceptual/casual/intuitive explanation).
2. Follow the **Conditional Language-Mix Mapping** in the style guide below — do NOT apply a single fixed English/Hindi ratio uniformly across all topics.
3. If the style guide notes insufficient sample variety to detect a pattern, match the primary language of the finalized topic's own visual description/transcript below (e.g., English-only lecture stays pure English; casual explanation with Hindi stays mixed Hinglish).

Context from video/screen:
{context_block}

Style guide:
{style_guide}

{examples_section}

Write the new note now in the user's exact style:"""
    return prompt, len(similar_notes)


def _generate_styled_note_sync(
    old_topic: str,
    style_guide: str,
    analysis: dict,
    transcript: str | None = None,
    topic_embedding: list[float] | None = None,
    model_name: str | None = None,
) -> str:
    """Generate a styled note using WRITING_MODEL (or explicit model_name) without touching vision/audio models."""
    prompt, _ = _build_note_prompt(old_topic, style_guide, analysis, transcript, topic_embedding)
    ref_images = load_handwriting_images(limit=4)
    try:
        return call_writing_model(prompt, model_name=model_name or WRITING_MODEL, image_paths=ref_images)
    except Exception as e:
        print(f"Writing model generation request failed: {e}")
        return f"[Note] {old_topic}: {analysis.get('description') or 'Captured during study session.'}"


@app.post("/test-writing-model")
async def test_writing_model(request: Request):
    """Compare note generation across all three writing models side by side without saving."""
    data = await request.json()
    topic = (data.get("topic") or "").strip()
    if not topic:
        raise HTTPException(status_code=400, detail="topic is required")

    analysis = {"description": (data.get("description") or "").strip()}
    transcript = (data.get("transcript") or "").strip() or None
    style_guide = await asyncio.to_thread(ensure_style_guide)
    emb = await asyncio.to_thread(get_embedding, topic)
    prompt, retrieved_count = await asyncio.to_thread(
        _build_note_prompt, topic, style_guide, analysis, transcript, emb
    )
    ref_images = load_handwriting_images(limit=4)

    async def _run_one(model_id: str) -> tuple[str, str]:
        try:
            text = await asyncio.to_thread(call_writing_model, prompt, model_id, ref_images)
            return model_id, text
        except Exception as exc:
            return model_id, f"[Error from {model_id}: {exc}]"

    pairs = await asyncio.gather(*(_run_one(m) for m in AVAILABLE_WRITING_MODELS))
    return {
        "status": "ok",
        "topic": topic,
        "active_writing_model": WRITING_MODEL,
        "retrieved_notes_count": retrieved_count,
        "results": dict(pairs),
    }


@app.post("/test-illustration")
async def test_illustration(request: Request):
    """Standalone test endpoint: generate a hand-drawn style sketch via Gemini and save to test_illustrations/."""
    data = await request.json()
    raw_prompt = (data.get("prompt") or "").strip()
    if not raw_prompt:
        raise HTTPException(status_code=400, detail="prompt is required")

    wrapped_prompt = f"{raw_prompt}. {TEST_ILLUSTRATION_STYLE}"
    try:
        img_bytes = await asyncio.to_thread(generate_illustration, wrapped_prompt)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    os.makedirs(TEST_ILLUSTRATIONS_DIR, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    fname = f"test_illustration_{stamp}.png"
    out_path = os.path.join(TEST_ILLUSTRATIONS_DIR, fname)
    with open(out_path, "wb") as f:
        f.write(img_bytes)

    return {
        "status": "ok",
        "file_path": os.path.abspath(out_path),
        "bytes": len(img_bytes),
        "prompt_used": wrapped_prompt,
    }


@app.post("/capture")
async def capture(request: Request):
    data = await request.json()
    base64str = data.get("image", "")
    if base64str.startswith("data:"):
        base64str = base64str.split(",", 1)[1]
    playback_speed = float(data.get("playback_speed", 1.0) or 1.0)
    playback_speed = max(0.5, min(4.0, playback_speed))
    global current_playback_speed
    current_playback_speed = playback_speed

    imgdata = base64.b64decode(base64str)
    os.makedirs("captures", exist_ok=True)
    filename = f"capture_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    path = os.path.join("captures", filename)
    with open(path, "wb") as f:
        f.write(imgdata)

    # Analyse the saved frame off the event loop to prevent blocking
    analysis = await asyncio.to_thread(analyze_image, path)
    print(f"[capture {filename} @ {playback_speed}x] Vision analysis: {analysis}")

    # --- Track rolling last‑5 classifications for nudge ---
    state = analysis.get("state", "neutral")
    classification_history.append(state)
    if len(classification_history) > 5:
        classification_history.pop(0)

    # --- In‑memory topic buffer logic ---
    topic = analysis.get("topic")
    now = datetime.datetime.now()

    # Ensure style guide is available
    style_guide = ensure_style_guide()
    effective_min_dwell = max(2.0, 6.0 / playback_speed)

    if topic:
        emb = await asyncio.to_thread(get_embedding, topic)
        global active_topic
        if active_topic is None:
            # First topic ever – start buffer and save initial study note if studying
            active_topic = {
                "topic": topic,
                "embedding": emb,
                "first_seen": now,
                "last_seen": now,
                "last_note_saved_at": now,
                "last_description": analysis.get("description", ""),
            }
            if state == "studying" and analysis.get("description"):
                styled_note = await asyncio.to_thread(
                    _generate_styled_note_sync, topic, style_guide, analysis, latest_transcript, emb
                )
                illustration_path = await asyncio.to_thread(
                    _decide_visual_and_generate_illustration, topic, styled_note
                )
                save_note(topic, styled_note, emb, illustration_path)
                print(f"INITIAL NOTE SAVED: {styled_note}")
        else:
            sim = cosine_similarity(active_topic["embedding"], emb)
            if sim > SIMILARITY_THRESHOLD:
                # Similar enough – check if enough dwell elapsed to save an incremental note
                active_topic["last_seen"] = now
                since_last_note = (now - active_topic.get("last_note_saved_at", active_topic["first_seen"])).total_seconds()
                new_desc = analysis.get("description", "")
                if since_last_note >= effective_min_dwell and new_desc != active_topic.get("last_description", ""):
                    styled_note = await asyncio.to_thread(
                        _generate_styled_note_sync, active_topic["topic"], style_guide, analysis, latest_transcript, emb
                    )
                    new_emb = await asyncio.to_thread(get_embedding, active_topic["topic"])
                    illustration_path = await asyncio.to_thread(
                        _decide_visual_and_generate_illustration, active_topic["topic"], styled_note
                    )
                    save_note(active_topic["topic"], styled_note, new_emb, illustration_path)
                    active_topic["last_note_saved_at"] = now
                    active_topic["last_description"] = new_desc
                    print(f"INCREMENTAL NOTE SAVED: {styled_note}")
            else:
                # Topic changed – finalize old topic if dwelled >= 2s, and always switch to new topic
                dwell = (now - active_topic["first_seen"]).total_seconds()
                if dwell >= 2.0 and active_topic.get("last_note_saved_at") == active_topic["first_seen"]:
                    old_topic = active_topic["topic"]
                    new_emb = await asyncio.to_thread(get_embedding, old_topic)
                    styled_note = await asyncio.to_thread(
                        _generate_styled_note_sync, old_topic, style_guide, analysis, latest_transcript, new_emb
                    )
                    illustration_path = await asyncio.to_thread(
                        _decide_visual_and_generate_illustration, old_topic, styled_note
                    )
                    save_note(old_topic, styled_note, new_emb, illustration_path)
                    print(f"STYLED NOTE SAVED: {styled_note}")

                active_topic = {
                    "topic": topic,
                    "embedding": emb,
                    "first_seen": now,
                    "last_seen": now,
                    "last_note_saved_at": now,
                    "last_description": analysis.get("description", ""),
                }
                if state == "studying" and analysis.get("description"):
                    styled_note = await asyncio.to_thread(
                        _generate_styled_note_sync, topic, style_guide, analysis, latest_transcript, emb
                    )
                    illustration_path = await asyncio.to_thread(
                        _decide_visual_and_generate_illustration, topic, styled_note
                    )
                    save_note(topic, styled_note, emb, illustration_path)
                    print(f"TOPIC SWITCH NOTE SAVED: {styled_note}")
    # If topic is None/empty, do nothing with the buffer

    # Build combined text for analysis: topic + transcript
    combined_text_parts = []
    if topic:
        combined_text_parts.append(f"topic: {topic}")
    if latest_transcript:
        combined_text_parts.append(f"transcript: {latest_transcript}")
    combined_text = " ".join(combined_text_parts) if combined_text_parts else ""

    # Update the analysis dict to include transcript
    analysis_with_transcript = dict(analysis)
    analysis_with_transcript["transcript"] = latest_transcript

    global latest_analysis
    latest_analysis = {
        "timestamp": now.isoformat(timespec="seconds"),
        "state": state,
        "topic": topic,
        "description": analysis.get("description", ""),
        "transcript": latest_transcript,
    }

    # Return status with enhanced analysis
    result = {"status": "ok", "filename": filename, "analysis": analysis_with_transcript}

    # In‑memory topic buffer logic now uses combined_text instead of topic alone
    # (The existing buffer logic below already reads `topic`; we'll keep using `topic`
    #  but the note generator downstream will receive combined_text. For now we just
    #  attach the transcript to the returned analysis.)

    return result


HANDWRITING_DIR_PATH = Path(__file__).resolve().parent / HANDWRITING_SAMPLES_DIR
HANDWRITING_DIR_PATH.mkdir(parents=True, exist_ok=True)
app.mount("/handwriting-samples", StaticFiles(directory=str(HANDWRITING_DIR_PATH)), name="handwriting_samples")

ILLUSTRATIONS_DIR_PATH = Path(__file__).resolve().parent / ILLUSTRATIONS_DIR
ILLUSTRATIONS_DIR_PATH.mkdir(parents=True, exist_ok=True)
app.mount("/illustrations", StaticFiles(directory=str(ILLUSTRATIONS_DIR_PATH)), name="illustrations")

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")