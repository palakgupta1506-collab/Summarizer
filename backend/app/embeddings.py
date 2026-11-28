"""Real embedding provider integration; no local or fabricated vectors."""

import os
from collections.abc import Sequence
from typing import Protocol

import httpx

OPENAI_EMBEDDINGS_URL = "https://api.openai.com/v1/embeddings"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536


class EmbeddingError(RuntimeError):
    """The configured embedding service did not return usable vectors."""


class EmbeddingProvider(Protocol):
    dimensions: int

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]: ...


class OpenAIEmbeddingProvider:
    dimensions = EMBEDDING_DIMENSIONS

    def __init__(self, client: httpx.Client, api_key: str | None = None, model: str | None = None) -> None:
        self.client = client
        self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
        self.model = model or os.getenv("OPENAI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self.api_key:
            raise EmbeddingError("OPENAI_API_KEY is not configured.")
        vectors: list[list[float]] = []
        try:
            for start in range(0, len(texts), 64):
                batch = list(texts[start:start + 64])
                response = self.client.post(
                    OPENAI_EMBEDDINGS_URL,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={"model": self.model, "input": batch},
                )
                response.raise_for_status()
                entries = response.json()["data"]
                ordered = sorted(entries, key=lambda item: item["index"])
                batch_vectors = [item["embedding"] for item in ordered]
                if len(batch_vectors) != len(batch):
                    raise EmbeddingError("Embedding service returned an unexpected number of vectors.")
                for vector in batch_vectors:
                    if len(vector) != self.dimensions:
                        raise EmbeddingError(f"Expected {self.dimensions}-dimension embeddings, received {len(vector)}.")
                    vectors.append([float(value) for value in vector])
        except EmbeddingError:
            raise
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            raise EmbeddingError(f"Embedding service request failed: {exc}") from exc
        return vectors
