from __future__ import annotations

from dataclasses import replace

from sentence_transformers import CrossEncoder

from ingestion.application.ports.reranker import Reranker
from ingestion.domain.entities import RetrievedChunk


class CrossEncoderReranker(Reranker):
    # Пересортировывает кандидатов через cross-encoder модель.
    def __init__(
        self,
        model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    ) -> None:
        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Пересортировывает кандидатов по релевантности вопросу.

        Args:
            query: Текст вопроса пользователя.
            candidates: Кандидаты, полученные из dense-поиска.

        Returns:
            Тот же набор чанков, отсортированный по убыванию score reranker'а.
        """
        pairs = [(query, candidate.content) for candidate in candidates]
        scores = self._model.predict(pairs)

        rescored = [
            replace(candidate, score=float(score))
            for candidate, score in zip(candidates, scores)
        ]

        return sorted(rescored, key=lambda c: c.score, reverse=True)