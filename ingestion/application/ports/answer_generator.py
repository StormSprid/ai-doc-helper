"""Порт для генерации ответа на вопрос клиента на основе найденного контекста."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ingestion.domain.entities import RetrievedChunk


class AnswerGenerator(ABC):
    @abstractmethod
    def generate(self, question: str, context_chunks: list[RetrievedChunk]) -> str:
        raise NotImplementedError