from __future__ import annotations
from abc import ABC, abstractmethod
class DocumentSource(ABC):

    @abstractmethod
    def read_all(self) -> list[tuple[str, str]]:
        raise NotImplementedError