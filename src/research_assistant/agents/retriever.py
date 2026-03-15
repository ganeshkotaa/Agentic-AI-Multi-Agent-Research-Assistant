from __future__ import annotations

from dataclasses import dataclass

from langchain_community.vectorstores import FAISS

from research_assistant.models.paper import Paper
from research_assistant.services.arxiv_service import ArxivService
from research_assistant.services.vector_store import VectorStoreService


@dataclass(slots=True)
class RetrieverResult:
    papers: list[Paper]
    vector_store: FAISS
    related_documents: list[dict[str, str]]


class PaperRetrieverAgent:
    def __init__(
        self,
        arxiv_service: ArxivService,
        vector_store_service: VectorStoreService,
    ) -> None:
        self.arxiv_service = arxiv_service
        self.vector_store_service = vector_store_service

    def run(self, topic: str, max_results: int) -> RetrieverResult:
        papers = self.arxiv_service.fetch_recent_papers(topic=topic, max_results=max_results)
        if not papers:
            raise ValueError(f"No ArXiv papers found for topic '{topic}'. Try a broader query.")
        vector_store = self.vector_store_service.build_index(topic, papers)
        related_docs = self.vector_store_service.search(vector_store, topic, top_k=min(5, len(papers)))
        related_documents = [
            {
                "title": doc.metadata.get("title", "Unknown title"),
                "summary": doc.metadata.get("summary", ""),
                "pdf_url": doc.metadata.get("pdf_url", ""),
            }
            for doc in related_docs
        ]
        return RetrieverResult(
            papers=papers,
            vector_store=vector_store,
            related_documents=related_documents,
        )
