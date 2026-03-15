from __future__ import annotations

from typing import Iterable

import arxiv

from research_assistant.models.paper import Paper


class ArxivService:
    def fetch_recent_papers(self, topic: str, max_results: int = 10) -> list[Paper]:
        client = arxiv.Client(page_size=max_results, delay_seconds=3, num_retries=3)
        search = arxiv.Search(
            query=topic,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.SubmittedDate,
        )
        return [self._to_paper(result) for result in client.results(search)]

    def _to_paper(self, result: arxiv.Result) -> Paper:
        authors = [author.name for author in result.authors]
        categories = list(result.categories) if isinstance(result.categories, Iterable) else []
        return Paper(
            title=result.title.strip().replace("\n", " "),
            summary=result.summary.strip().replace("\n", " "),
            authors=authors,
            published=result.published.isoformat(),
            updated=result.updated.isoformat(),
            pdf_url=result.pdf_url,
            entry_id=result.entry_id,
            primary_category=result.primary_category,
            categories=categories,
        )
