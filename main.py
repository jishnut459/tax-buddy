import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ingest import ingest_pdf
from rag import TaxBotRAG

app = FastAPI(title="TaxBot India")
app.mount("/static", StaticFiles(directory="static"), name="static")

DATA_DIR = Path("data/pdfs")
DATA_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/")
def read_index():
    index_path = Path("static/index.html")
    if not index_path.exists():
        raise HTTPException(status_code=500, detail="Static UI not found.")
    return FileResponse(index_path)


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Only PDF uploads are supported.")

    destination = DATA_DIR / file.filename
    with destination.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    result = ingest_pdf(destination)
    return result


@app.post("/chat")
async def chat(payload: dict):
    question = payload.get("question") if isinstance(payload, dict) else None
    if not question or not isinstance(question, str) or not question.strip():
        raise HTTPException(status_code=400, detail="A non-empty 'question' field is required.")

    taxbot = TaxBotRAG()
    answer, sources = taxbot.get_answer(question.strip())
    return {"answer": answer, "sources": sources}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
