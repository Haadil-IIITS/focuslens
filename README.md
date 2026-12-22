# Focus Notes

## Setup

```bash
# 1. Create and activate a Python virtualenv
python -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\activate

# 2. Install Python dependencies
pip install -r requirements.txt
```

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
