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
    processing_status: Literal["not_started", "processing", "processed", "needs_ocr", "error"] = "not_started"
    processing_error: str | None = None
    page_count: int | None = None
    pages_needing_ocr: list[int] = Field(default_factory=list)
    document_metadata: dict[str, str] = Field(default_factory=dict)
    embedding_status: Literal["not_configured", "available", "error"] = "not_configured"
    embedding_error: str | None = None


class SearchResponse(BaseModel):
    query: str
    papers: list[Paper]
    providers_searched: list[str]
    provider_errors: dict[str, str] = Field(default_factory=dict)


class LibraryResponse(BaseModel):
    papers: list[Paper]


class Passage(BaseModel):
    passage_id: str
    paper_id: str
    page_number: int
    page_label: str | None = None
    section_heading: str | None = None
    chunk_index: int
    text: str
    embedding: list[float] | None = None


class PassageView(BaseModel):
    passage_id: str
    paper_id: str
    page_number: int
    page_label: str | None = None
    section_heading: str | None = None
    chunk_index: int
    text: str


class PassageListResponse(BaseModel):
    paper_id: str
    passages: list[PassageView]


class PassageSearchHit(BaseModel):
    passage_id: str
    paper_id: str
    paper_title: str
    page_number: int
    page_label: str | None = None
    section_heading: str | None = None
    chunk_index: int
    text: str
    score: float
    pdf_url: str | None = None
    source_url: HttpUrl | None = None


class PassageSearchResponse(BaseModel):
    query: str
    results: list[PassageSearchHit]
    semantic_available: bool
    warnings: list[str] = Field(default_factory=list)
