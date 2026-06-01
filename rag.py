import os
from typing import List

import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions

try:
    from anthropic import Anthropic, HUMAN_PROMPT, AI_PROMPT
except ImportError:
    from anthropic import Client as Anthropic
    HUMAN_PROMPT = "\n\nHuman: "
    AI_PROMPT = "\n\nAssistant: "

from ingest import create_chroma_client, get_taxbot_collection


SYSTEM_PROMPT = (
    "You are an Indian income tax assistant. Answer ONLY based on the provided context from the IT Act / CBDT circulars. "
    "Always cite the source document. If the context does not cover the question, say so clearly. "
    "Add a disclaimer that users should consult a CA for personal tax advice. "
    "Always append: 'Please consult a Chartered Accountant for advice specific to your situation.'"
)


class TaxBotRAG:
    def __init__(
        self,
        api_key: str | None = None,
        collection_name: str = "taxbot",
        persist_directory: str = "chroma_db",
        model: str = "claude-opus-4-6",
    ):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.model = model
        self.client = create_chroma_client(persist_directory=self.persist_directory)
        self.collection = get_taxbot_collection(self.client, collection_name=self.collection_name)
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable is required for LLM calls.")
        self.anthropic_client = Anthropic(api_key=self.api_key)

    def retrieve_chunks(self, question: str, top_k: int = 5) -> List[dict]:
        results = self.collection.query(
            query_texts=[question],
            n_results=top_k,
            include=["documents", "metadatas"],
        )

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        hits = []
        for doc, metadata in zip(documents, metadatas):
            if doc and metadata:
                hits.append({
                    "document": doc,
                    "source": metadata.get("source", "unknown source"),
                    "year": metadata.get("year", "unknown year"),
                    "chunk_index": metadata.get("chunk_index", "unknown"),
                })
        return hits

    def build_prompt(self, question: str, hits: List[dict]) -> str:
        sections = []
        for hit in hits:
            label = f"[{hit['source']} | year={hit['year']} | chunk={hit['chunk_index']}]"
            sections.append(f"{label}\n{hit['document']}".strip())

        context_block = "\n\n---\n\n".join(sections)
        prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            "Context:\n"
            f"{context_block}\n\n"
            f"Question: {question}\n"
        )
        return prompt

    def query_llm(self, prompt: str) -> str:
        prompt_text = f"{HUMAN_PROMPT}{prompt}{AI_PROMPT}"
        response = self.anthropic_client.completions.create(
            model=self.model,
            prompt=prompt_text,
            max_tokens_to_sample=1024,
            temperature=0.0,
        )
        return getattr(response, "completion", response.get("completion", "")).strip()

    def get_answer(self, question: str) -> tuple[str, List[str]]:
        hits = self.retrieve_chunks(question)
        if not hits:
            return (
                "I could not find relevant information in the indexed IT Act or CBDT circular content. "
                "Please consult a Chartered Accountant for advice specific to your situation.",
                [],
            )

        prompt = self.build_prompt(question, hits)
        answer = self.query_llm(prompt)
        sources = []
        for hit in hits:
            label = f"{hit['source']} ({hit['year']})"
            if label not in sources:
                sources.append(label)

        return answer, sources
