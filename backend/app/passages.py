"""JSON and PostgreSQL passage stores behind one retrieval interface."""

from collections import Counter
from collections.abc import Sequence
import json
import math
import os
from pathlib import Path
import re
import threading

from pydantic import ValidationError

from app.models import Passage

TOKEN_PATTERN = re.compile(r"[\w]+", re.UNICODE)


class PassageRepository:
    def replace_for_paper(self, paper_id: str, passages: Sequence[Passage]) -> None:
        raise NotImplementedError

    def has_embeddings(self) -> bool:
        raise NotImplementedError

    def search_keyword(self, query: str, limit: int) -> list[Passage]:
        raise NotImplementedError

    def search_semantic(self, vector: Sequence[float], limit: int) -> list[Passage]:
        raise NotImplementedError

    def get_for_paper(self, paper_id: str) -> list[Passage]:
        raise NotImplementedError


class JSONPassageRepository(PassageRepository):
    """Local fallback for development and single-user installs."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def replace_for_paper(self, paper_id: str, passages: Sequence[Passage]) -> None:
        with self._lock:
            remaining = [passage for passage in self._read() if passage.paper_id != paper_id]
            remaining.extend(passages)
            self._write(remaining)

    def has_embeddings(self) -> bool:
        with self._lock:
            return any(passage.embedding for passage in self._read())

    def search_keyword(self, query: str, limit: int) -> list[Passage]:
        terms = [token.casefold() for token in TOKEN_PATTERN.findall(query)]
        if not terms:
            return []
        with self._lock:
            passages = self._read()
        documents = [TOKEN_PATTERN.findall(passage.text.casefold()) for passage in passages]
        if not documents:
            return []
        frequencies = [Counter(tokens) for tokens in documents]
        document_frequency = Counter(term for term in set(terms) for counts in frequencies if counts[term] > 0)
        average_length = sum(len(tokens) for tokens in documents) / len(documents) or 1.0
        scored: list[tuple[float, int, Passage]] = []
        k1, b = 1.2, 0.75
        for index, passage in enumerate(passages):
            length = len(documents[index])
            score = 0.0
            for term in set(terms):
                term_frequency = frequencies[index][term]
                if term_frequency == 0:
                    continue
                df = document_frequency[term]
                inverse_frequency = math.log(1.0 + (len(passages) - df + 0.5) / (df + 0.5))
                denominator = term_frequency + k1 * (1.0 - b + b * length / average_length)
                score += inverse_frequency * term_frequency * (k1 + 1.0) / denominator
            if score > 0:
                scored.append((score, -passage.chunk_index, passage))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [passage for _, _, passage in scored[:limit]]

    def search_semantic(self, vector: Sequence[float], limit: int) -> list[Passage]:
        query_norm = math.sqrt(sum(value * value for value in vector))
        if not query_norm:
            return []
        scored: list[tuple[float, int, Passage]] = []
        with self._lock:
            passages = self._read()
        for passage in passages:
            candidate = passage.embedding
            if not candidate or len(candidate) != len(vector):
                continue
            candidate_norm = math.sqrt(sum(value * value for value in candidate))
            if not candidate_norm:
                continue
            similarity = sum(left * right for left, right in zip(vector, candidate, strict=True)) / (query_norm * candidate_norm)
            scored.append((similarity, -passage.chunk_index, passage))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [passage for _, _, passage in scored[:limit]]

    def get_for_paper(self, paper_id: str) -> list[Passage]:
        with self._lock:
            return [passage for passage in self._read() if passage.paper_id == paper_id]

    def _read(self) -> list[Passage]:
        if not self.path.exists():
            return []
        try:
            records = json.loads(self.path.read_text(encoding="utf-8"))
            return [Passage.model_validate(item) for item in records]
        except (json.JSONDecodeError, OSError, ValidationError, TypeError):
            return []

    def _write(self, passages: list[Passage]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        temp_path.write_text(json.dumps([item.model_dump() for item in passages]), encoding="utf-8")
        os.replace(temp_path, self.path)


class PostgresPassageRepository(PassageRepository):
    """Optional pgvector/FTS store. Paper metadata remains in the library repository."""

    def __init__(self, database_url: str, migrations_dir: Path) -> None:
        self.database_url = database_url
        self._migrate(migrations_dir)

    def _migrate(self, migrations_dir: Path) -> None:
        import psycopg
        from pgvector.psycopg import register_vector

        with psycopg.connect(self.database_url) as connection:
            connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
            register_vector(connection)
            connection.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations "
                "(version integer PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
            )
            applied = {row[0] for row in connection.execute("SELECT version FROM schema_migrations").fetchall()}
            for migration in sorted(migrations_dir.glob("*.sql")):
                version = int(migration.name.split("_", 1)[0])
                if version in applied:
                    continue
                connection.execute(migration.read_text(encoding="utf-8"), prepare=False)
                connection.execute("INSERT INTO schema_migrations(version) VALUES (%s)", (version,))

    def _connection(self):
        import psycopg
        from pgvector.psycopg import register_vector

        connection = psycopg.connect(self.database_url)
        register_vector(connection)
        return connection

    def replace_for_paper(self, paper_id: str, passages: Sequence[Passage]) -> None:
        from pgvector import Vector

        rows = [(
            item.passage_id, item.paper_id, item.page_number, item.page_label,
            item.section_heading, item.chunk_index, item.text,
            Vector(item.embedding) if item.embedding is not None else None,
        ) for item in passages]
        with self._connection() as connection:
            connection.execute("DELETE FROM paper_passages WHERE paper_id = %s", (paper_id,))
            if rows:
                connection.executemany(
                    "INSERT INTO paper_passages "
                    "(passage_id,paper_id,page_number,page_label,section_heading,chunk_index,content,embedding) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s)", rows,
                )

    def has_embeddings(self) -> bool:
        with self._connection() as connection:
            return bool(connection.execute("SELECT EXISTS(SELECT 1 FROM paper_passages WHERE embedding IS NOT NULL)").fetchone()[0])

    def search_keyword(self, query: str, limit: int) -> list[Passage]:
        sql = """SELECT passage_id,paper_id,page_number,page_label,section_heading,chunk_index,content
                 FROM paper_passages
                 WHERE search_document @@ websearch_to_tsquery('english', %s)
                 ORDER BY ts_rank_cd(search_document, websearch_to_tsquery('english', %s)) DESC
                 LIMIT %s"""
        with self._connection() as connection:
            rows = connection.execute(sql, (query, query, limit)).fetchall()
        return [_passage_from_row(row) for row in rows]

    def search_semantic(self, vector: Sequence[float], limit: int) -> list[Passage]:
        from pgvector import Vector

        sql = """SELECT passage_id,paper_id,page_number,page_label,section_heading,chunk_index,content
                 FROM paper_passages WHERE embedding IS NOT NULL
                 ORDER BY embedding <=> %s LIMIT %s"""
        with self._connection() as connection:
            rows = connection.execute(sql, (Vector(vector), limit)).fetchall()
        return [_passage_from_row(row) for row in rows]

    def get_for_paper(self, paper_id: str) -> list[Passage]:
        sql = """SELECT passage_id,paper_id,page_number,page_label,section_heading,chunk_index,content
                 FROM paper_passages WHERE paper_id = %s ORDER BY chunk_index"""
        with self._connection() as connection:
            rows = connection.execute(sql, (paper_id,)).fetchall()
        return [_passage_from_row(row) for row in rows]


def _passage_from_row(row) -> Passage:
    return Passage(
        passage_id=row[0], paper_id=row[1], page_number=row[2], page_label=row[3],
        section_heading=row[4], chunk_index=row[5], text=row[6],
    )
