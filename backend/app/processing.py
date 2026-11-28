"""Orchestrates extraction, chunk persistence, and optional real embeddings."""

from pathlib import Path

from app.documents import PDFProcessingError, chunk_document, extract_pdf
from app.embeddings import EmbeddingError, EmbeddingProvider
from app.library import PaperLibrary
from app.models import Paper
from app.passages import PassageRepository


class PDFDocumentProcessor:
    def __init__(
        self,
        library: PaperLibrary,
        passages: PassageRepository,
        upload_dir: Path,
        embedding_provider: EmbeddingProvider | None = None,
    ) -> None:
        self.library = library
        self.passages = passages
        self.upload_dir = upload_dir
        self.embedding_provider = embedding_provider

    def process(self, paper_id: str) -> Paper:
        paper = self.library.get(paper_id)
        if paper is None:
            raise PDFProcessingError("Paper was not found in the research library.")
        if paper.provider != "upload" or not paper.pdf_url:
            raise PDFProcessingError("Only a locally uploaded PDF can be processed in this milestone.")

        filename = Path(str(paper.pdf_url)).name
        source_path = self.upload_dir / filename
        if source_path.parent != self.upload_dir or not source_path.is_file():
            return self._mark_error(paper, "The uploaded PDF file is missing from local storage.")

        self.library.update(paper.model_copy(update={"processing_status": "processing", "processing_error": None}))
        try:
            extracted = extract_pdf(source_path)
            passages = chunk_document(paper.paper_id, extracted)
            embedding_status = "not_configured"
            embedding_error = None
            if self.embedding_provider and passages:
                try:
                    vectors = self.embedding_provider.embed_texts([passage.text for passage in passages])
                    if len(vectors) != len(passages):
                        raise EmbeddingError("Embedding service returned a vector count that did not match the passage count.")
                    passages = [passage.model_copy(update={"embedding": vector}) for passage, vector in zip(passages, vectors, strict=True)]
                    embedding_status = "available"
                except (EmbeddingError, ValueError) as exc:
                    embedding_status = "error"
                    embedding_error = str(exc)

            self.passages.replace_for_paper(paper.paper_id, passages)
            if extracted.pages_needing_ocr:
                processing_status = "needs_ocr"
                pages = ", ".join(map(str, extracted.pages_needing_ocr))
                processing_error = (
                    f"Selectable text could not be extracted from PDF page(s) {pages}. "
                    "OCR is not implemented; other text pages, if any, were indexed."
                )
            elif not passages:
                processing_status = "error"
                processing_error = "No selectable text was found. This PDF may be blank or contain only vector outlines."
            else:
                processing_status = "processed"
                processing_error = None

            title = extracted.metadata.get("title") or paper.title
            authors = paper.authors
            metadata_author = extracted.metadata.get("author")
            if not authors and metadata_author:
                authors = [name.strip() for name in metadata_author.split(";") if name.strip()] or [metadata_author]
            updated = paper.model_copy(update={
                "title": title,
                "authors": authors,
                "page_count": len(extracted.pages),
                "pages_needing_ocr": extracted.pages_needing_ocr,
                "document_metadata": extracted.metadata,
                "processing_status": processing_status,
                "processing_error": processing_error,
                "embedding_status": embedding_status,
                "embedding_error": embedding_error,
            })
            self.library.update(updated)
            return updated
        except PDFProcessingError as exc:
            return self._mark_error(paper, str(exc))
        except Exception as exc:
            return self._mark_error(paper, f"PDF processing failed: {exc}")

    def _mark_error(self, paper: Paper, message: str) -> Paper:
        updated = paper.model_copy(update={"processing_status": "error", "processing_error": message})
        self.library.update(updated)
        return updated
