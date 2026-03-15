from __future__ import annotations

from pathlib import Path

from langchain_community.docstore.document import Document
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from research_assistant.models.paper import Paper


class VectorStoreService:
    def __init__(self, api_key: str, model_name: str, persist_dir: Path) -> None:
        self.persist_dir = persist_dir
        if not api_key:
            raise ValueError("GOOGLE_API_KEY is missing. Add it to your .env file.")
        self.embeddings = GoogleGenerativeAIEmbeddings(
            google_api_key=api_key,
            model=model_name,
        )

    def build_index(self, topic: str, papers: list[Paper]) -> FAISS:
        docs = [self._paper_to_document(paper) for paper in papers]
        store = FAISS.from_documents(docs, self.embeddings)
        target_dir = self.persist_dir / self._slugify(topic)
        target_dir.mkdir(parents=True, exist_ok=True)
        store.save_local(str(target_dir))
        return store

    def search(
        self, store: FAISS, query: str, top_k: int = 5
    ) -> list[Document]:
        return store.similarity_search(query, k=top_k)

    def _paper_to_document(self, paper: Paper) -> Document:
        content = (
            f"Title: {paper.title}\n"
            f"Authors: {paper.display_authors}\n"
            f"Published: {paper.published}\n"
            f"Primary Category: {paper.primary_category}\n"
            f"Summary: {paper.summary}\n"
            f"PDF: {paper.pdf_url}\n"
        )
        return Document(page_content=content, metadata=paper.to_metadata())

    def _slugify(self, value: str) -> str:
        safe = "".join(char.lower() if char.isalnum() else "-" for char in value)
        return "-".join(part for part in safe.split("-") if part)
