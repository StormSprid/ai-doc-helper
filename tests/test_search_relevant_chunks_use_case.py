from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock

import pytest

from ingestion.application.use_cases.search_relevant_chunks import SearchRelevantChunksUseCase
from ingestion.domain.entities import RetrievedChunk


def _make_chunk(content: str = "text", score: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(
        content=content,
        section_title="Раздел",
        category="cards",
        document_title="Документ",
        version="1.0",
        updated_at=date(2024, 1, 1),
        score=score,
    )


@pytest.fixture
def deps():
    embedding_service = MagicMock()
    embedding_service.embed_query.return_value = [0.1] * 384

    search_repo = MagicMock()
    reranker = MagicMock()

    use_case = SearchRelevantChunksUseCase(
        embedding_service=embedding_service,
        search_repository=search_repo,
        reranker=reranker,
    )
    return use_case, embedding_service, search_repo, reranker


class TestSearchRelevantChunksUseCase:

    def test_embed_query_called_with_question(self, deps):
        """Проверяет, что embedding_service получает на вход именно текст вопроса."""
        use_case, embedding_service, search_repo, reranker = deps
        candidates = [_make_chunk()]
        search_repo.search.return_value = candidates
        reranker.rerank.return_value = candidates

        use_case.execute("Как заблокировать карту?")

        embedding_service.embed_query.assert_called_once_with("Как заблокировать карту?")

    def test_search_called_with_candidate_pool_size(self, deps):
        """Проверяет, что репозитарий получает candidate_pool_size, а не top_k.
        Это важно: на этапе поиска достаём больше кандидатов, чем отдаём пользователю."""
        use_case, embedding_service, search_repo, reranker = deps
        candidates = [_make_chunk()]
        search_repo.search.return_value = candidates
        reranker.rerank.return_value = candidates

        use_case.execute("вопрос", candidate_pool_size=30, top_k=5)

        search_repo.search.assert_called_once_with([0.1] * 384, top_k=30)

    def test_returns_top_k_from_reranked(self, deps):
        """Проверяет, что из результатов reranker'а возвращаются только первые top_k."""
        use_case, embedding_service, search_repo, reranker = deps
        all_reranked = [_make_chunk(f"chunk {i}") for i in range(10)]
        search_repo.search.return_value = all_reranked
        reranker.rerank.return_value = all_reranked

        result = use_case.execute("вопрос", top_k=3)

        assert len(result) == 3
        assert result == all_reranked[:3]

    def test_returns_empty_list_when_no_candidates_found(self, deps):
        """Проверяет ранний выход: если репозитарий вернул пустой список,
        reranker не вызывается и сразу возвращается []."""
        use_case, embedding_service, search_repo, reranker = deps
        search_repo.search.return_value = []

        result = use_case.execute("вопрос")

        assert result == []
        reranker.rerank.assert_not_called()

    def test_reranker_called_with_question_and_candidates(self, deps):
        """Проверяет, что reranker получает исходный вопрос и кандидатов из репозитория."""
        use_case, embedding_service, search_repo, reranker = deps
        candidates = [_make_chunk("a"), _make_chunk("b")]
        search_repo.search.return_value = candidates
        reranker.rerank.return_value = candidates

        use_case.execute("вопрос по карте")

        reranker.rerank.assert_called_once_with("вопрос по карте", candidates)

    def test_returns_all_when_reranker_returns_fewer_than_top_k(self, deps):
        """Проверяет граничный случай: если reranker вернул меньше top_k результатов,
        возвращаются все, без IndexError."""
        use_case, embedding_service, search_repo, reranker = deps
        candidates = [_make_chunk("only one")]
        search_repo.search.return_value = candidates
        reranker.rerank.return_value = candidates

        result = use_case.execute("вопрос", top_k=10)

        assert result == candidates

    def test_default_candidate_pool_and_top_k(self, deps):
        """Проверяет дефолтные значения параметров: pool=20, top_k=5."""
        use_case, embedding_service, search_repo, reranker = deps
        candidates = [_make_chunk(f"c{i}") for i in range(20)]
        search_repo.search.return_value = candidates
        reranker.rerank.return_value = candidates

        result = use_case.execute("вопрос")

        search_repo.search.assert_called_once_with([0.1] * 384, top_k=20)
        assert len(result) == 5
