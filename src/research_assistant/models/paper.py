from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Paper:
    title: str
    summary: str
    authors: list[str]
    published: str
    updated: str
    pdf_url: str
    entry_id: str
    primary_category: str
    categories: list[str] = field(default_factory=list)

    def to_metadata(self) -> dict[str, Any]:
        data = asdict(self)
        data["authors"] = ", ".join(self.authors)
        data["categories"] = ", ".join(self.categories)
        return data

    @property
    def display_authors(self) -> str:
        return ", ".join(self.authors)
