from __future__ import annotations

from abc import ABC, abstractmethod

from ingestion.domain.entities import RetrievedChunk


class Reranker(ABC):

    @abstractmethod
    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        raise NotImplementedError