"""Порт для проверки, что сгенерированный ответ подтверждён контекстом."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ingestion.domain.entities import GroundingResult, RetrievedChunk


class GroundingChecker(ABC):
    @abstractmethod
    def check(
        self, answer: str, context_chunks: list[RetrievedChunk], threshold: float
    ) -> GroundingResult:
        raise NotImplementedError