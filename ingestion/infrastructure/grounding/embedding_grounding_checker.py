from __future__ import annotations

import math
import re

from ingestion.application.ports.embedding_service import EmbeddingService
from ingestion.application.ports.grounding_checker import GroundingChecker
from ingestion.domain.entities import GroundingResult, RetrievedChunk, StatementAttribution

_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")

# Порог сходства для отдельного утверждения — деталь именно этой реализации,
# не часть контракта порта. Подобран как разумная отправная точка, требует
# калибровки на eval-датасете.
_DEFAULT_STATEMENT_SIMILARITY_THRESHOLD = 0.75


class EmbeddingGroundingChecker(GroundingChecker):
    """Проверяет ответ на соответствие контексту через сходство эмбеддингов."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        statement_similarity_threshold: float = _DEFAULT_STATEMENT_SIMILARITY_THRESHOLD,
    ) -> None:
        """Инициализирует checker сервисом эмбеддингов и порогом сходства.

        Args:
            embedding_service: Сервис для получения векторов утверждений и чанков.
            statement_similarity_threshold: Минимальное косинусное сходство,
                при котором утверждение считается подтверждённым каким-либо чанком.
        """
        self._embedding_service = embedding_service
        self._statement_similarity_threshold = statement_similarity_threshold

    def check(
        self, answer: str, context_chunks: list[RetrievedChunk], threshold: float
    ) -> GroundingResult:
        """Проверяет ответ по предложениям на соответствие контексту.

        Args:
            answer: Сгенерированный ответ.
            context_chunks: Контекст, использованный при генерации ответа.
            threshold: Минимальный faithfulness_score для is_grounded = True.

        Returns:
            GroundingResult с разбивкой по утверждениям и итоговым score.
        """
        statements = self._split_into_statements(answer)

        if not statements:
            return GroundingResult(statements=[], faithfulness_score=0.0, is_grounded=False)

        chunk_texts = [chunk.content for chunk in context_chunks]
        chunk_embeddings = self._embedding_service.embed_passages(chunk_texts)

        attributions: list[StatementAttribution] = []
        supported_count = 0

        for statement in statements:
            statement_embedding = self._embedding_service.embed_query(statement)

            best_similarity = -1.0
            best_chunk: RetrievedChunk | None = None

            for chunk, chunk_embedding in zip(context_chunks, chunk_embeddings):
                similarity = self._cosine_similarity(statement_embedding, chunk_embedding)
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_chunk = chunk

            is_supported = best_similarity >= self._statement_similarity_threshold
            if is_supported:
                supported_count += 1

            attributions.append(
                StatementAttribution(
                    statement=statement,
                    is_supported=is_supported,
                    supporting_chunk=best_chunk if is_supported else None,
                    similarity=best_similarity,
                )
            )

        faithfulness_score = supported_count / len(statements)

        return GroundingResult(
            statements=attributions,
            faithfulness_score=faithfulness_score,
            is_grounded=faithfulness_score >= threshold,
        )

    def _split_into_statements(self, text: str) -> list[str]:
        """Разбивает текст на предложения по знакам . ! ?"""
        sentences = _SENTENCE_SPLIT_PATTERN.split(text.strip())
        return [s.strip() for s in sentences if s.strip()]

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        """Считает косинусное сходство между двумя векторами."""
        dot_product = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot_product / (norm_a * norm_b)