"""Shared provider contract and errors."""

from typing import Protocol

from app.models import Paper


class ProviderError(RuntimeError):
    """Raised when a research provider cannot return a usable response."""


class PaperProvider(Protocol):
    name: str

    def search(self, query: str, limit: int) -> list[Paper]: ...
