from pathlib import Path

from app.documents import chunk_document, extract_pdf
from app.library import PaperLibrary
from app.models import Paper, Passage
from app.passages import JSONPassageRepository
from app.processing import PDFDocumentProcessor

FIXTURES = Path(__file__).parent / "fixtures"


def test_known_pdf_extracts_metadata_text_and_original_page_numbers() -> None:
    document = extract_pdf(FIXTURES / "known_research.pdf")

    assert len(document.pages) == 2
    assert document.metadata["title"] == "Known Page Test Paper"
    assert document.metadata["author"] == "Ada Researcher"
    assert document.pages[0].page_number == 1
    assert document.pages[0].page_label == "1"
    assert "page-aware extraction" in " ".join(document.pages[0].text.split())
    assert document.pages[1].page_number == 2
    assert "held-out dataset" in document.pages[1].text
    assert document.pages_needing_ocr == []


def test_scanned_page_is_reported_without_claiming_ocr() -> None:
    document = extract_pdf(FIXTURES / "scanned_page.pdf")

    assert document.pages[0].page_number == 1
    assert document.pages[0].text == ""
    assert document.pages_needing_ocr == [1]


def test_processing_marks_scanned_pages_for_ocr_without_claiming_support(tmp_path: Path) -> None:
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    stored_path = upload_dir / "scanned.pdf"
    stored_path.write_bytes((FIXTURES / "scanned_page.pdf").read_bytes())
    library = PaperLibrary(tmp_path / "library.json")
    record = Paper(
        paper_id="upload:scan", title="scanned_page", provider="upload", providers=["upload"],
        full_text_available=True, pdf_url="/api/v1/papers/uploads/scanned.pdf",
    )
    library.add(record)
    passage_store = JSONPassageRepository(tmp_path / "passages.json")

    processed = PDFDocumentProcessor(library, passage_store, upload_dir).process(record.paper_id)

    assert processed.processing_status == "needs_ocr"
    assert processed.pages_needing_ocr == [1]
    assert "OCR is not implemented" in (processed.processing_error or "")
    assert passage_store.get_for_paper(record.paper_id) == []


def test_chunking_preserves_section_page_and_overlap() -> None:
    document = extract_pdf(FIXTURES / "known_research.pdf")
    passages = chunk_document("paper:known", document, chunk_chars=220, overlap_chars=50)

    first_page = [passage for passage in passages if passage.page_number == 1]
    second_page = [passage for passage in passages if passage.page_number == 2]
    assert first_page and second_page
    assert all(passage.section_heading == "Introduction" for passage in first_page)
    assert all(passage.section_heading == "Methods" for passage in second_page)
    assert all(passage.paper_id == "paper:known" for passage in passages)
    assert [passage.chunk_index for passage in passages] == list(range(len(passages)))
    if len(first_page) > 1:
        assert first_page[0].text[-35:] in first_page[1].text


def test_chunking_rejects_invalid_overlap() -> None:
    document = extract_pdf(FIXTURES / "known_research.pdf")
    try:
        chunk_document("paper:known", document, chunk_chars=200, overlap_chars=200)
    except ValueError as exc:
        assert "smaller" in str(exc)
    else:
        raise AssertionError("Invalid chunk overlap should be rejected.")
