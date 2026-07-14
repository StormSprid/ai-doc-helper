from __future__ import annotations

from abc import ABC, abstractmethod

from ingestion.domain.entities import RetrievedChunk


class ChunkSearchRepository(ABC):
    @abstractmethod
    def search(self, query_embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        raise NotImplementedError