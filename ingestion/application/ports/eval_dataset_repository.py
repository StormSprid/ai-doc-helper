"""Порт для получения провалидированных вопросов eval-датасета."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ingestion.domain.entities import EvalQuestion


class EvalDatasetRepository(ABC):
    @abstractmethod
    def fetch_validated_questions(self) -> list[EvalQuestion]:
        raise NotImplementedError