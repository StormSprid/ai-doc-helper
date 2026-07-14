from __future__ import annotations
from abc import ABC, abstractmethod
from ingestion.domain.entities import Document


class DocumentParser(ABC):
    @abstractmethod
    def parse(self, raw_text: str, filepath: str) -> Document:
        raise NotImplementedError