# TaxBot India

A RAG-based Indian income tax chatbot using FastAPI, ChromaDB, and Claude.

## Setup

1. Create a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set your Claude API key:
   ```bash
   export ANTHROPIC_API_KEY="your_api_key"
   ```
   On Windows PowerShell:
   ```powershell
   $env:ANTHROPIC_API_KEY = "your_api_key"
   ```

## Run

```bash
uvicorn main:app --reload
```

Open `http://localhost:8000` to use the chat UI.

## Ingest a PDF

```bash
python ingest.py data/pdfs/your-document.pdf --year 2026 --source "IT Act Consolidated"
```

Or upload using POST `/ingest` from a client.

## API

- `POST /chat` — `{ "question": "..." }`
- `POST /ingest` — `multipart/form-data` file upload
- `GET /` — serves `static/index.html`
