"""Regenerate the small, source-controlled PDFs used by extraction tests."""

from pathlib import Path

import pymupdf as fitz

FIXTURES = Path(__file__).parent / "fixtures"


def create_fixtures() -> None:
    FIXTURES.mkdir(exist_ok=True)
    document = fitz.open()
    document.set_metadata({"title": "Known Page Test Paper", "author": "Ada Researcher", "subject": "PDF extraction fixture"})
    first = document.new_page()
    first.insert_text((72, 72), "Introduction", fontsize=16)
    first.insert_textbox((72, 100, 520, 450), "\n\n".join([
        "This first page contains a known passage about evidence retrieval and page-aware extraction.",
        "The retrieval system should preserve this exact page number so readers can verify each cited passage in its source document.",
        "Overlap between chunks should retain nearby context while the section heading remains attached to the correct passage.",
    ]), fontsize=11, lineheight=1.4)
    second = document.new_page()
    second.insert_text((72, 72), "Methods", fontsize=16)
    second.insert_textbox((72, 100, 520, 450), "The second page describes the experimental methods and reports that the evaluation used a held-out dataset.", fontsize=11)
    document.set_page_labels([
        {"startpage": 0, "prefix": "", "style": "D", "firstpagenum": 1},
        {"startpage": 1, "prefix": "", "style": "D", "firstpagenum": 2},
    ])
    document.save(FIXTURES / "known_research.pdf")
    document.close()

    text_source = fitz.open()
    text_page = text_source.new_page()
    text_page.insert_text((72, 72), "This is a scanned-page marker.")
    image_bytes = text_page.get_pixmap(matrix=fitz.Matrix(0.5, 0.5), alpha=False).tobytes("png")
    text_source.close()
    scanned = fitz.open()
    scanned_page = scanned.new_page()
    scanned_page.insert_image(scanned_page.rect, stream=image_bytes)
    scanned.save(FIXTURES / "scanned_page.pdf")
    scanned.close()


if __name__ == "__main__":
    create_fixtures()
