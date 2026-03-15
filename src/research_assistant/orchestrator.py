from __future__ import annotations

from dataclasses import dataclass

from research_assistant.agents.critic import CriticAgent
from research_assistant.agents.retriever import PaperRetrieverAgent, RetrieverResult
from research_assistant.agents.summarizer import SummarizerAgent
from research_assistant.agents.trend_analyzer import TrendAnalyzerAgent
from research_assistant.config import VECTOR_STORE_DIR, load_settings
from research_assistant.services.arxiv_service import ArxivService
from research_assistant.services.llm_service import LLMService
from research_assistant.services.vector_store import VectorStoreService


@dataclass(slots=True)
class ResearchRunResult:
    retrieval: RetrieverResult
    critic_report: str
    trend_report: str
    summary_report: str


class ResearchAssistantOrchestrator:
    def __init__(self) -> None:
        settings = load_settings()
        vector_store_service = VectorStoreService(
            api_key=settings.google_api_key,
            model_name=settings.embedding_model,
            persist_dir=VECTOR_STORE_DIR,
        )
        self.retriever = PaperRetrieverAgent(ArxivService(), vector_store_service)
        self.settings = settings

    def run(self, topic: str, max_results: int | None = None) -> ResearchRunResult:
        result_count = max_results or self.settings.max_results
        retrieval = self.retriever.run(topic=topic, max_results=result_count)

        llm = LLMService(
            api_key=self.settings.google_api_key,
            model_name=self.settings.chat_model,
        ).build_llm()

        critic_report = CriticAgent(llm).run(topic, retrieval.papers)
        trend_report = TrendAnalyzerAgent(llm).run(topic, retrieval.papers)
        summary_report = SummarizerAgent(llm).run(topic, retrieval.papers)

        return ResearchRunResult(
            retrieval=retrieval,
            critic_report=critic_report,
            trend_report=trend_report,
            summary_report=summary_report,
        )
