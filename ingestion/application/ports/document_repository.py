from __future__ import annotations

from abc import ABC, abstractmethod

from ingestion.domain.entities import Document


class DocumentRepository(ABC):
    @abstractmethod
    def save(self, document: Document) -> None:
        raise NotImplementedError
