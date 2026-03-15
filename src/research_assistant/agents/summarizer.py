from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

from research_assistant.models.paper import Paper


class SummarizerAgent:
    def __init__(self, llm) -> None:
        self.chain = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a research synthesis assistant. Produce a structured, practical summary "
                    "for researchers, including key contributions, open problems, and future directions.",
                ),
                (
                    "human",
                    "Topic: {topic}\n\n"
                    "Summarize the following papers. Include:\n"
                    "1. High-level overview\n"
                    "2. Key contributions by paper\n"
                    "3. Open problems\n"
                    "4. Promising future research directions\n\n"
                    "{paper_context}",
                ),
            ]
        ) | llm

    def run(self, topic: str, papers: list[Paper]) -> str:
        paper_context = "\n\n".join(
            f"Title: {paper.title}\nPublished: {paper.published}\nSummary: {paper.summary}"
            for paper in papers
        )
        return self.chain.invoke({"topic": topic, "paper_context": paper_context}).content
