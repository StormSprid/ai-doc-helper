from __future__ import annotations

from ingestion.application.ports.chunk_search_repository import ChunkSearchRepository
from ingestion.application.ports.embedding_service import EmbeddingService
from ingestion.application.ports.reranker import Reranker
from ingestion.domain.entities import RetrievedChunk


class SearchRelevantChunksUseCase:
    def __init__(
        self,
        embedding_service: EmbeddingService,
        search_repository: ChunkSearchRepository,
        reranker: Reranker,
    ) -> None:
        """Инициализирует use case зависимостями через порты.

        Args:
            embedding_service: Сервис для получения эмбеддинга вопроса.
            search_repository: Репозиторий для поиска кандидатов по вектору.
            reranker: Сервис для пересортировки кандидатов.
        """
        self._embedding_service = embedding_service
        self._search_repository = search_repository
        self._reranker = reranker

    def execute(
        self,
        question: str,
        candidate_pool_size: int = 20,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:

        query_embedding = self._embedding_service.embed_query(question)

        candidates = self._search_repository.search(
            query_embedding, top_k=candidate_pool_size
        )

        if not candidates:
            return []

        reranked = self._reranker.rerank(question, candidates)

        return reranked[:top_k]