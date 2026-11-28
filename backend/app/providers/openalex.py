"""OpenAlex Works API adapter."""

import os

import httpx

from app.models import Paper
from app.providers.base import ProviderError

OPENALEX_URL = "https://api.openalex.org/works"


def _abstract_from_index(index: dict[str, list[int]] | None) -> str | None:
    if not index:
        return None
    words: list[str | None] = []
    for word, positions in index.items():
        for position in positions:
            if position >= len(words):
                words.extend([None] * (position + 1 - len(words)))
            words[position] = word
    abstract = " ".join(word for word in words if word)
    return abstract or None


class OpenAlexProvider:
    name = "openalex"

    def __init__(self, client: httpx.Client) -> None:
        self.client = client

    def search(self, query: str, limit: int) -> list[Paper]:
        try:
            params = {
                "search": query,
                "per-page": limit,
                "select": "id,doi,title,authorships,publication_year,abstract_inverted_index,primary_location,best_oa_location,open_access",
            }
            api_key = os.getenv("OPENALEX_API_KEY")
            headers = {}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            response = self.client.get(OPENALEX_URL, params=params, headers=headers)
            response.raise_for_status()
            works = response.json().get("results", [])
        except (httpx.HTTPError, ValueError, AttributeError) as exc:
            raise ProviderError(f"OpenAlex search failed: {exc}") from exc

        papers: list[Paper] = []
        for work in works:
            title = (work.get("title") or "").strip()
            if not title:
                continue
            doi = _clean_doi(work.get("doi"))
            primary = work.get("primary_location") or {}
            best_open = work.get("best_oa_location") or {}
            open_access = work.get("open_access") or {}
            pdf_url = best_open.get("pdf_url") or primary.get("pdf_url")
            source_url = primary.get("landing_page_url") or (f"https://doi.org/{doi}" if doi else work.get("id"))
            openalex_id = work.get("id")
            normalized_id = f"openalex:{openalex_id.rsplit('/', 1)[-1]}" if openalex_id else None
            authors = [
                authorship.get("author", {}).get("display_name", "")
                for authorship in work.get("authorships", [])
            ]
            papers.append(Paper(
                paper_id=normalized_id or (f"doi:{doi}" if doi else _fallback_id(title)),
                title=title,
                authors=[name for name in authors if name],
                abstract=_abstract_from_index(work.get("abstract_inverted_index")),
                publication_year=work.get("publication_year"),
                doi=doi,
                source_url=source_url,
                pdf_url=pdf_url,
                provider=self.name,
                providers=[self.name],
                full_text_available=bool(pdf_url or open_access.get("is_oa")),
            ))
        return papers


def _clean_doi(value: str | None) -> str | None:
    if not value:
        return None
    return value.removeprefix("https://doi.org/").removeprefix("http://doi.org/")


def _fallback_id(title: str) -> str:
    return "openalex:title:" + " ".join(title.lower().split())
