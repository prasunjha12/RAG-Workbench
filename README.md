# RAG Evaluation Workbench

A local workspace for exploring a practical RAG question: **why did the system produce this answer, and how can I make it better?** Add a document, inspect its chunks, see what retrieval finds, generate a cited answer, and save the run for review.

Built with **FastAPI + pgvector** on PostgreSQL, with a React frontend and Docker Compose deployment.

## What it does

- Upload text-based PDF and TXT files and inspect their chunks.
- Search semantically and inspect ranked passages and similarity scores before generation.
- Generate answers grounded in retrieved context with source citations.
- Create reusable evaluation cases and view run history with recall and token-overlap metrics.
- Rate answers (1–5) and track runs over time.

## Testing and CI

21 pytest tests cover chunking, retrieval, generation, and the OpenRouter transport. GitHub Actions runs the suite on every push across Python 3.10–3.12.

```bash
cd backend
pip install -r requirements.txt
python -m pytest tests/ -v
```

## Run it locally

### Without Docker (mock mode — no API key needed)

```bash
cd backend
pip install -r requirements.txt
RAG_WORKBENCH_MOCK=1 python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000/docs for the interactive API docs. In mock mode, embeddings and answers are generated deterministically without calling OpenRouter, so you can develop and demo offline.

### With Docker Compose (full app + real OpenRouter)

You'll need Docker Desktop and an OpenRouter API key.

```bash
cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY
docker compose up --build -d
```

Open [the workbench](http://localhost:5173). The API is at [localhost:8000](http://localhost:8000), with interactive API docs at [localhost:8000/docs](http://localhost:8000/docs).

Stop with `docker compose down`.

## Where your data goes

Uploaded files and the PostgreSQL database are kept in persistent Docker volumes on your machine. There is no cloud bucket configured. In real mode, the app sends extracted text to OpenRouter for embeddings and retrieved passages to OpenRouter to generate answers. Use documents you're comfortable sending to the model provider.

Your API key belongs in your local `.env` file. Keep it private; Git excludes that file.

This version supports PDFs with an extractable text layer; it does not run OCR on scanned PDFs.
