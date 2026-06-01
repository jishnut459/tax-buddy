import os
from pathlib import Path

import fitz
import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
from langchain.text_splitter import RecursiveCharacterTextSplitter


def create_chroma_client(persist_directory: str = "chroma_db") -> chromadb.Client:
    settings = Settings(chroma_db_impl="duckdb+parquet", persist_directory=persist_directory)
    return chromadb.Client(settings=settings)


def get_taxbot_collection(client: chromadb.Client, collection_name: str = "taxbot") -> chromadb.api.models.Collection:
    embedding_fn = embedding_functions.SentenceTransformersEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    if collection_name in [collection.name for collection in client.list_collections()]:
        return client.get_collection(name=collection_name, embedding_function=embedding_fn)
    return client.create_collection(name=collection_name, embedding_function=embedding_fn)


def extract_text_from_pdf(file_path: Path) -> str:
    document = fitz.open(file_path)
    pages = []
    for page_index in range(len(document)):
        page = document.load_page(page_index)
        text = page.get_text()
        if text.strip():
            pages.append(text)
    return "\n\n".join(pages)


def ingest_pdf(file_path: Path, source_name: str | None = None, year: str | None = None, persist_directory: str = "chroma_db", collection_name: str = "taxbot") -> dict:
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    source_name = source_name or file_path.name
    year = year or "unknown"
    text = extract_text_from_pdf(file_path)
    if not text.strip():
        raise ValueError("No text could be extracted from the PDF.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_text(text)
    if not chunks:
        raise ValueError("PDF text splitting produced no chunks.")

    client = create_chroma_client(persist_directory=persist_directory)
    collection = get_taxbot_collection(client, collection_name=collection_name)

    ids = [f"{file_path.stem}-{index}" for index in range(len(chunks))]
    metadatas = [
        {
            "source": source_name,
            "year": year,
            "chunk_index": index,
            "filename": file_path.name,
        }
        for index in range(len(chunks))
    ]

    collection.add(ids=ids, documents=chunks, metadatas=metadatas)

    try:
        client.persist()
    except AttributeError:
        pass

    return {
        "status": "indexed",
        "filename": file_path.name,
        "chunks_indexed": len(chunks),
        "source": source_name,
        "year": year,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ingest a PDF into ChromaDB for TaxBot India.")
    parser.add_argument("pdf_path", type=Path, help="Path to the PDF file to ingest.")
    parser.add_argument("--year", type=str, default=None, help="Optional year metadata for the source.")
    parser.add_argument("--source", type=str, default=None, help="Optional source label for the PDF.")
    parser.add_argument("--collection", type=str, default="taxbot", help="ChromaDB collection name.")
    parser.add_argument("--persist-dir", type=str, default="chroma_db", help="ChromaDB persistence directory.")
    args = parser.parse_args()

    result = ingest_pdf(
        file_path=args.pdf_path,
        source_name=args.source,
        year=args.year,
        collection_name=args.collection,
        persist_directory=args.persist_dir,
    )
    print(result)
