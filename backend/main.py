import os
import base64
import datetime
import json
import math
import requests
import sqlite3
from fastapi import FastAPI, Request

app = FastAPI()

# ----------------------------------------------------------------------
# Directories & constants
# ----------------------------------------------------------------------
SAMPLE_NOTES_DIR = "sample_notes"
STYLE_GUIDE_PATH = "style_guide.txt"
DB_PATH = "notes.db"

SIMILARITY_THRESHOLD = 0.85   # cosine similarity threshold for topic merging
MIN_DWELL_SECONDS    = 20     # minimum dwell time before a topic can be finalized

# Audio capture directory
AUDIO_CAPTURES_DIR = "audio_captures"

# Transcription engine preference: try faster-whisper first, then fallback Whisper API
USE_FASTER_WHISPER = True  # set False if faster-whisper not available or too slow

# ----------------------------------------------------------------------
# Embedding model selection
# ----------------------------------------------------------------------
# 1) Try local Ollama nomic-embed-text first.
OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"
OLLAMA_EMBED_MODEL = "nomic-embed-text"

# 2) Fallback to Glyph‑Cluster API (which provides an embeddings endpoint).
GLYPH_EMBED_URL = "https://api.glyph-cluster.com/v1/embeddings"
GLYPH_API_KEY = os.getenv("GLYPH_API_KEY", "")  # set env var if you have a key

def get_embedding(topic: str) -> list[float]:
    """Return an embedding vector for *topic* using whichever model is available."""
    # Try Ollama first
    try:
        payload = {"model": OLLAMA_EMBED_MODEL, "input": topic}
        resp = requests.post(OLLAMA_EMBED_URL, json=payload, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            emb = data.get("embedding")
            if emb:
                return emb
    except Exception:
        pass

    # Fallback to Glyph‑Cluster API
    if GLYPH_API_KEY:
        try:
            payload = {"input": topic, "model": "glyph-embed"}
            headers = {"Authorization": f"Bearer {GLYPH_API_KEY}"}
            resp = requests.post(GLYPH_EMBED_URL, json=payload, headers=headers, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                emb = data.get("embedding")
                if emb:
                    return emb
        except Exception:
            pass

    # Last resort: return a zero vector (will cause similarity = 0, forcing new buffer)
    return [0.0] * 768

# ----------------------------------------------------------------------
# In‑memory topic buffer
# ----------------------------------------------------------------------
active_topic = None  # dict: {topic: str, embedding: list[float], first_seen: datetime, last_seen: datetime}

# Rolling last‑5 classifications for nudge logic\n# Latest transcript from audio capture (best‑effort)\nlatest_transcript = None  # str or None
classification_history = []  # list of "studying"|"distracted"|"neutral", max len 5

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

# ----------------------------------------------------------------------
# Generate style guide from sample notes using the LLM
# ----------------------------------------------------------------------
def generate_style_guide(notes: list[str]) -> str:
    """Ask the LLM to produce a short style guide based on the provided notes.
    The guide includes: English/Hindi mix ratio, tone, bullet vs prose,
    abbreviations used.
    Returns the guide as a plain string.
    """
    # Build a brief prompt: show first few notes (up to 5) and ask for style guide.
    sample_text = "\n".join(notes[:5])
    prompt = f"""You are to analyse the following user‑written notes (each separated by ---) and produce a short style guide for a note‑taking app. The guide should specify:

1. Approximate English‑to‑Hindi language mix (e.g., 70% English, 30% Hindi).
2. Overall tone (friendly, formal, casual, encouraging, etc.).
3. Preferred format: bullet points or prose paragraphs.
4. Any common abbreviations or shorthand the user employs.

Notes:
{sample_text}

Return **only** the guide as concise bullet points, no extra commentary.
"""
    # Use Glyph‑Cluster chat completions (same endpoint as vision but with text)
    VISION_ANALYSIS_API = "https://api.glyph-cluster.com/v1/chat/completions"
    VISION_MODEL = "glyph-cluster"
    payload = {
        "model": VISION_MODEL,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0,
    }
    headers = {}
    if GLYPH_API_KEY:
        headers["Authorization"] = f"Bearer {GLYPH_API_KEY}"
    resp = requests.post(VISION_ANALYSIS_API, json=payload, headers=headers, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"Style‑guide generation failed: {resp.status_code} {resp.text}")
    data = resp.json()
    content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
    return content.strip()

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
- Language mix: 60% English, 40% Hindi
- Tone: friendly and encouraging
- Format: bullet points
- Abbreviations: none defined
"""
        with open(STYLE_GUIDE_PATH, "w", encoding="utf-8") as f:
            f.write(guide)
        return guide
    guide = generate_style_guide(notes)
    with open(STYLE_GUIDE_PATH, "w", encoding="utf-8") as f:
        f.write(guide)
    return guide

# ----------------------------------------------------------------------
# SQLite helpers
# ----------------------------------------------------------------------
def init_db():
    """Create the notes table if it does not exist."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            topic TEXT,
            content TEXT,
            created_at TEXT,
            embedding TEXT
        )
        """
    )
    conn.commit()
    conn.close()

def save_note(topic: str, content: str, embedding: list[float]):
    """Insert a styled note into the SQLite database."""
    emb_json = json.dumps(embedding)
    created = datetime.datetime.utcnow().isoformat()
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO notes (topic, content, created_at, embedding) VALUES (?, ?, ?, ?)",
        (topic, content, created, emb_json),
    )
    conn.commit()
    conn.close()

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

VISION_PROMPT = """You are an assistant for a focus-note taking app. Look at the provided image (a screenshot or webcam frame) and answer the following:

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

def analyze_image(image_path: str) -> dict:
    """Send an image to the Glyph‑Cluster vision API and return parsed JSON."""
    with open(image_path, "rb") as f:
        img_bytes = f.read()
    base64_img = base64.b64encode(img_bytes).decode("utf-8")
    payload = {
        "model": VISION_MODEL,
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": VISION_PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}}
            ]}
        ],
        "temperature": 0,
    }
    headers = {}
    if GLYPH_API_KEY:
        headers["Authorization"] = f"Bearer {GLYPH_API_KEY}"
    resp = requests.post(VISION_ANALYSIS_API, json=payload, headers=headers, timeout=30)
    if resp.status_code != 200:
        print(f"Vision API error {resp.status_code}: {resp.text}")
        return {"description": "", "state": "neutral", "topic": None}
    data = resp.json()
    # Expected: data["choices"][0]["message"]["content"] contains JSON string
    content = data.get("choices", [{}])[0].get("message", {}).get("content", "{}")
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        parsed = {"description": content, "state": "neutral", "topic": None}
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
    return {"distracted_count": distracted_count, "nudge": nudge}


@app.get("/notes")
async def list_notes():
    """Return all saved notes from SQLite as a list of dicts."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "SELECT id, topic, content, created_at, embedding FROM notes ORDER BY created_at DESC"
    )
    rows = cur.fetchall()
    conn.close()
    notes = []
    for row in rows:
        note_id, topic, content, created_at, emb_json = row
        notes.append(
            {
                "id": note_id,
                "topic": topic,
                "content": content,
                "created_at": created_at,
                "embedding": json.loads(emb_json) if emb_json else None,
            }
        )
    return {"notes": notes}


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

    # Decode and save with timestamp
    try:
        import base64 as _b64
        audio_data = _b64.b64decode(audio_b64)
    except Exception as e:
        return {"status": "error", "detail": f"bad base64: {e}"}

    os.makedirs(AUDIO_CAPTURES_DIR, exist_ok=True)
    filename = f"audio_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.raw"
    path = os.path.join(AUDIO_CAPTURES_DIR, filename)
    with open(path, "wb") as f:
        f.write(audio_data)

    # Attempt transcription
    transcript = transcribe_audio_base64(audio_b64)

    return {
        "status": "ok",
        "filename": filename,
        "audio_path": path,
        "transcript": transcript,
    }


@app.post("/capture")
async def capture(request: Request):
    data = await request.json()
    base64str = data.get("image", "")
    if base64str.startswith("data:"):
        base64str = base64str.split(",", 1)[1]
    imgdata = base64.b64decode(base64str)
    os.makedirs("captures", exist_ok=True)
    filename = f"capture_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    path = os.path.join("captures", filename)
    with open(path, "wb") as f:
        f.write(imgdata)

    # Analyse the saved frame
    analysis = analyze_image(path)
    print(f"[capture {filename}] Vision analysis: {analysis}")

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

    if topic:
        emb = get_embedding(topic)
        global active_topic
        if active_topic is None:
            # First topic ever – start buffer
            active_topic = {
                "topic": topic,
                "embedding": emb,
                "first_seen": now,
                "last_seen": now,
            }
        else:
            sim = cosine_similarity(active_topic["embedding"], emb)
            if sim > SIMILARITY_THRESHOLD:
                # Similar enough – just update last_seen
                active_topic["last_seen"] = now
            else:
                # Not similar enough → check dwell time
                dwell = (now - active_topic["first_seen"]).total_seconds()
                if dwell >= MIN_DWELL_SECONDS:
                    # Finalize old topic: generate a styled note
                    old_topic = active_topic["topic"]
                    # Gather two example notes (use first two from sample notes or DB)
                    example_notes = load_sample_notes(SAMPLE_NOTES_DIR)[:2]
                    # If not enough sample notes, use placeholder examples
                    if len(example_notes) < 2:
                        example_notes = [
                            "Remember to drink water every hour.",
                            "Take short breaks to stay focused.",
                        ]
                    # Build prompt for LLM to write a note in the cached style
                    prompt = f"""Using the following style guide, write a short note (2‑3 sentences) about the topic "{old_topic}". \
The note should match the style: language mix, tone, bullet vs prose, abbreviations as specified.

Style guide:
{style_guide}

Two example notes from the user:
{example_notes[0]}

{example_notes[1]}

Write the new note now:"""
                    # Call LLM
                    VISION_ANALYSIS_API2 = "https://api.glyph-cluster.com/v1/chat/completions"
                    payload2 = {
                        "model": VISION_MODEL,
                        "messages": [
                            {"role": "user", "content": prompt}
                        ],
                        "temperature": 0,
                    }
                    headers2 = {}
                    if GLYPH_API_KEY:
                        headers2["Authorization"] = f"Bearer {GLYPH_API_KEY}"
                    resp2 = requests.post(VISION_ANALYSIS_API2, json=payload2, headers=headers2, timeout=30)
                    if resp2.status_code != 200:
                        print(f"LLM note generation error: {resp2.status_code} {resp2.text}")
                        styled_note = f"[Failed to generate note] {old_topic}"
                    else:
                        content = resp2.json().get("choices", [{}])[0].get("message", {}).get("content", "")
                        styled_note = content.strip()

                    # Save to SQLite (need embedding for the new topic)
                    new_emb = get_embedding(old_topic)
                    save_note(old_topic, styled_note, new_emb)

                    print(f"STYLED NOTE SAVED: {styled_note}")

                    # Start new buffer with the new topic
                    active_topic = {
                        "topic": topic,
                        "embedding": emb,
                        "first_seen": now,
                        "last_seen": now,
                    }
                else:
                    # Not enough dwell yet, keep old topic alive but update last_seen
                    active_topic["last_seen"] = now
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

    # Return status with enhanced analysis
    result = {"status": "ok", "filename": filename, "analysis": analysis_with_transcript}

    # In‑memory topic buffer logic now uses combined_text instead of topic alone
    # (The existing buffer logic below already reads `topic`; we'll keep using `topic`
    #  but the note generator downstream will receive combined_text. For now we just
    #  attach the transcript to the returned analysis.)

    return result