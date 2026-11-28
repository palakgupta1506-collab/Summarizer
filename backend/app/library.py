"""Small JSON-backed repository for the single-user research workspace."""

import json
import os
import re
import threading
from pathlib import Path

from pydantic import ValidationError

from app.models import Paper


class PaperLibrary:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def list(self) -> list[Paper]:
        with self._lock:
            return self._read()

    def get(self, paper_id: str) -> Paper | None:
        with self._lock:
            return next((paper for paper in self._read() if paper.paper_id == paper_id), None)

    def update(self, paper: Paper) -> bool:
        with self._lock:
            papers = self._read()
            for index, existing in enumerate(papers):
                if existing.paper_id == paper.paper_id:
                    papers[index] = paper
                    self._write(papers)
                    return True
            return False

    def add(self, paper: Paper) -> tuple[Paper, bool]:
        with self._lock:
            papers = self._read()
            key = _dedupe_key(paper)
            for index, existing in enumerate(papers):
                if _dedupe_key(existing) == key:
                    use_incoming = paper.full_text_available and not existing.full_text_available
                    preferred = paper if use_incoming else existing
                    merged = preferred.model_copy(update={
                        "paper_id": existing.paper_id,
                        "title": existing.title,
                        "authors": existing.authors or paper.authors,
                        "abstract": existing.abstract or paper.abstract,
                        "publication_year": existing.publication_year or paper.publication_year,
                        "doi": existing.doi or paper.doi,
                        "source_url": preferred.source_url or existing.source_url or paper.source_url,
                        "pdf_url": preferred.pdf_url or existing.pdf_url or paper.pdf_url,
                        "providers": list(dict.fromkeys([*existing.providers, *paper.providers])),
                        "full_text_available": existing.full_text_available or paper.full_text_available,
                        "uploaded_filename": existing.uploaded_filename or paper.uploaded_filename,
                    })
                    if merged != existing:
                        papers[index] = merged
                        self._write(papers)
                    return merged, False
            papers.append(paper)
            self._write(papers)
            return paper, True

    def remove(self, paper_id: str) -> bool:
        with self._lock:
            papers = self._read()
            remaining = [paper for paper in papers if paper.paper_id != paper_id]
            if len(remaining) == len(papers):
                return False
            self._write(remaining)
            return True

    def _read(self) -> list[Paper]:
        if not self.path.exists():
            return []
        try:
            records = json.loads(self.path.read_text(encoding="utf-8"))
            return [Paper.model_validate(item) for item in records]
        except (json.JSONDecodeError, OSError, ValidationError):
            return []

    def _write(self, papers: list[Paper]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        temp_path.write_text(json.dumps([paper.model_dump(mode="json") for paper in papers], indent=2), encoding="utf-8")
        os.replace(temp_path, self.path)


def _dedupe_key(paper: Paper) -> str:
    if paper.provider == "upload":
        return "upload:" + paper.paper_id
    if paper.doi:
        doi = paper.doi.lower().removeprefix("https://doi.org/").removeprefix("http://doi.org/")
        return "doi:" + doi
    title = re.sub(r"[^\w]+", " ", paper.title.casefold()).strip()
    return "title:" + title + ":" + str(paper.publication_year or "")
