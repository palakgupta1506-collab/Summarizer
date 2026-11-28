from pathlib import Path

from app.library import PaperLibrary
from app.models import Paper


def paper(paper_id: str = "oa:1", doi: str = "10.1234/example") -> Paper:
    return Paper(paper_id=paper_id, title="A useful paper", doi=doi, provider="openalex", providers=["openalex"])


def test_library_add_is_idempotent_persists_and_removes(tmp_path: Path) -> None:
    repository = PaperLibrary(tmp_path / "library.json")
    stored, created = repository.add(paper())
    assert created is True
    duplicate = Paper(
        paper_id="arxiv:duplicate", title="A useful paper", doi="10.1234/example",
        provider="arxiv", providers=["arxiv"], full_text_available=True,
        pdf_url="https://arxiv.org/pdf/example.pdf",
    )
    merged, created = repository.add(duplicate)
    assert created is False
    assert merged.paper_id == stored.paper_id
    assert merged.providers == ["openalex", "arxiv"]
    assert merged.full_text_available is True

    reloaded = PaperLibrary(tmp_path / "library.json")
    assert reloaded.list() == [merged]
    assert reloaded.remove(merged.paper_id) is True
    assert reloaded.remove(merged.paper_id) is False
    assert reloaded.list() == []
