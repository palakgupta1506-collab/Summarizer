"""Provider-neutral paper records shared by discovery and the library."""

from typing import Literal

from pydantic import BaseModel, Field, HttpUrl


class Paper(BaseModel):
    paper_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    abstract: str | None = None
    publication_year: int | None = None
    doi: str | None = None
    source_url: HttpUrl | None = None
    pdf_url: HttpUrl | str | None = None
    provider: Literal["openalex", "arxiv", "upload"]
    providers: list[str] = Field(default_factory=list)
    full_text_available: bool = False
    uploaded_filename: str | None = None


class SearchResponse(BaseModel):
    query: str
    papers: list[Paper]
    providers_searched: list[str]
    provider_errors: dict[str, str] = Field(default_factory=dict)


class LibraryResponse(BaseModel):
    papers: list[Paper]
