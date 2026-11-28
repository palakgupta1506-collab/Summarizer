"""arXiv Atom API adapter."""

import re
import xml.etree.ElementTree as ET

import httpx

from app.models import Paper
from app.providers.base import ProviderError

ARXIV_URL = "https://export.arxiv.org/api/query"
ATOM = "http://www.w3.org/2005/Atom"
ARXIV = "http://arxiv.org/schemas/atom"


class ArxivProvider:
    name = "arxiv"

    def __init__(self, client: httpx.Client) -> None:
        self.client = client

    def search(self, query: str, limit: int) -> list[Paper]:
        try:
            response = self.client.get(ARXIV_URL, params={
                "search_query": f'all:{query}', "start": 0, "max_results": limit,
                "sortBy": "relevance", "sortOrder": "descending",
            })
            response.raise_for_status()
            root = ET.fromstring(response.text)
        except (httpx.HTTPError, ET.ParseError) as exc:
            raise ProviderError(f"arXiv search failed: {exc}") from exc

        papers: list[Paper] = []
        for entry in root.findall(f"{{{ATOM}}}entry"):
            title = " ".join((entry.findtext(f"{{{ATOM}}}title") or "").split())
            if not title:
                continue
            abstract = " ".join((entry.findtext(f"{{{ATOM}}}summary") or "").split()) or None
            source = entry.findtext(f"{{{ATOM}}}id")
            identifier = source.rsplit("/", 1)[-1] if source else title
            pdf_url = next((
                link.attrib.get("href") for link in entry.findall(f"{{{ATOM}}}link")
                if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf"
            ), None)
            if not pdf_url and source:
                pdf_url = re.sub(r"/abs/", "/pdf/", source) + ".pdf"
            published = entry.findtext(f"{{{ATOM}}}published") or ""
            doi = entry.findtext(f"{{{ARXIV}}}doi")
            authors = [
                (author.findtext(f"{{{ATOM}}}name") or "").strip()
                for author in entry.findall(f"{{{ATOM}}}author")
            ]
            papers.append(Paper(
                paper_id=f"arxiv:{identifier}", title=title,
                authors=[name for name in authors if name], abstract=abstract,
                publication_year=int(published[:4]) if published[:4].isdigit() else None,
                doi=doi, source_url=source, pdf_url=pdf_url, provider=self.name,
                providers=[self.name], full_text_available=bool(pdf_url),
            ))
        return papers
