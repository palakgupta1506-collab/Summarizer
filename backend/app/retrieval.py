"""Hybrid keyword/vector retrieval with reciprocal-rank fusion."""

from collections.abc import Sequence

from app.embeddings import EmbeddingError, EmbeddingProvider
from app.models import Paper, PassageSearchHit, PassageSearchResponse
from app.passages import PassageRepository

RRF_K = 60


class HybridSearchService:
    def __init__(self, passages: PassageRepository, embedding_provider: EmbeddingProvider | None = None) -> None:
        self.passages = passages
        self.embedding_provider = embedding_provider

    def search(self, query: str, papers: Sequence[Paper], limit: int = 20) -> PassageSearchResponse:
        keyword_results = self.passages.search_keyword(query, limit * 3)
        semantic_results = []
        semantic_available = False
        warnings: list[str] = []

        if self.embedding_provider is None:
            warnings.append("Semantic search is off because OPENAI_API_KEY is not configured. Keyword search is still available.")
        elif not self.passages.has_embeddings():
            warnings.append("No passage embeddings are stored yet. Reprocess PDFs after configuring the embedding service.")
        else:
            try:
                query_vectors = self.embedding_provider.embed_texts([query])
                if len(query_vectors) != 1:
                    raise EmbeddingError("Embedding service did not return one vector for the search query.")
                semantic_results = self.passages.search_semantic(query_vectors[0], limit * 3)
                semantic_available = True
            except (EmbeddingError, ValueError) as exc:
                warnings.append(f"Semantic search could not run: {exc} Keyword search results are still available.")

        paper_by_id = {paper.paper_id: paper for paper in papers}
        scores: dict[str, float] = {}
        passages_by_id = {}
        for ranked in (keyword_results, semantic_results):
            for rank, passage in enumerate(ranked, start=1):
                scores[passage.passage_id] = scores.get(passage.passage_id, 0.0) + 1.0 / (RRF_K + rank)
                passages_by_id[passage.passage_id] = passage

        hits: list[PassageSearchHit] = []
        for passage_id, score in sorted(scores.items(), key=lambda item: item[1], reverse=True):
            passage = passages_by_id[passage_id]
            paper = paper_by_id.get(passage.paper_id)
            if paper is None:
                continue
            hits.append(PassageSearchHit(
                passage_id=passage.passage_id,
                paper_id=paper.paper_id,
                paper_title=paper.title,
                page_number=passage.page_number,
                page_label=passage.page_label,
                section_heading=passage.section_heading,
                chunk_index=passage.chunk_index,
                text=passage.text,
                score=score,
                pdf_url=str(paper.pdf_url) if paper.pdf_url else None,
                source_url=paper.source_url,
            ))
            if len(hits) >= limit:
                break
        return PassageSearchResponse(query=query, results=hits, semantic_available=semantic_available, warnings=warnings)
