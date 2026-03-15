from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

from research_assistant.models.paper import Paper


class CriticAgent:
    def __init__(self, llm) -> None:
        self.chain = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a rigorous research critic. Evaluate paper quality, novelty, "
                    "methodological soundness, evidence strength, limitations, and practical impact.",
                ),
                (
                    "human",
                    "Topic: {topic}\n\n"
                    "Evaluate the following papers. Provide concise bullet points per paper.\n\n"
                    "{paper_context}",
                ),
            ]
        ) | llm

    def run(self, topic: str, papers: list[Paper]) -> str:
        paper_context = "\n\n".join(
            f"Title: {paper.title}\nAuthors: {paper.display_authors}\nSummary: {paper.summary}"
            for paper in papers
        )
        return self.chain.invoke({"topic": topic, "paper_context": paper_context}).content
