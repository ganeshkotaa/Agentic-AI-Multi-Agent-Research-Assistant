from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

from research_assistant.models.paper import Paper


class TrendAnalyzerAgent:
    def __init__(self, llm) -> None:
        self.chain = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You analyze a set of research papers to identify themes, trends, "
                    "benchmarks, common methods, and emerging opportunities.",
                ),
                (
                    "human",
                    "Topic: {topic}\n\n"
                    "Analyze the following recent papers and identify field-level trends, recurring "
                    "methods, benchmarks, and open gaps.\n\n{paper_context}",
                ),
            ]
        ) | llm

    def run(self, topic: str, papers: list[Paper]) -> str:
        paper_context = "\n\n".join(
            f"Title: {paper.title}\nCategories: {', '.join(paper.categories)}\nSummary: {paper.summary}"
            for paper in papers
        )
        return self.chain.invoke({"topic": topic, "paper_context": paper_context}).content
