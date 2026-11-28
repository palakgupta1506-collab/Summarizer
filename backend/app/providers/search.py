"""Provider fan-out, graceful error reporting, and cross-source deduplication."""

import re
from collections.abc import Sequence

from app.models import Paper, SearchResponse
from app.providers.base import PaperProvider


class SearchUnavailable(RuntimeError):
    """All configured providers failed for a search request."""


class PaperSearchService:
    def __init__(self, providers: Sequence[PaperProvider]) -> None:
        self.providers = providers

    def search(self, query: str, limit: int = 20) -> SearchResponse:
        papers: list[Paper] = []
        errors: dict[str, str] = {}
        for provider in self.providers:
            try:
                papers.extend(provider.search(query, limit))
            except Exception as exc:
                errors[provider.name] = str(exc)
        if not papers and errors and len(errors) == len(self.providers):
            raise SearchUnavailable("All paper providers are currently unavailable.")
        return SearchResponse(
            query=query,
            papers=deduplicate_papers(papers),
            providers_searched=[provider.name for provider in self.providers],
            provider_errors=errors,
        )


def deduplicate_papers(papers: list[Paper]) -> list[Paper]:
    unique: dict[str, Paper] = {}
    for paper in papers:
        key = f"doi:{paper.doi.lower()}" if paper.doi else _title_key(paper.title)
        existing = unique.get(key)
        if existing is None:
            unique[key] = paper
            continue
        merged_providers = list(dict.fromkeys([*existing.providers, *paper.providers]))
        chosen = paper if (paper.full_text_available and not existing.full_text_available) else existing
        unique[key] = chosen.model_copy(update={"providers": merged_providers})
    return list(unique.values())


def _title_key(title: str) -> str:
    return "title:" + re.sub(r"[^a-z0-9]+", " ", title.casefold()).strip()
