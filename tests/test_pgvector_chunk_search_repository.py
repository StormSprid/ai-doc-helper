from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock, patch

import pytest

from ingestion.infrastructure.search.pgvector_chunk_search_repository import (
    PgVectorChunkSearchRepository,
    _SEARCH_SQL,
)
from ingestion.domain.entities import RetrievedChunk


def _make_row(
    content: str = "текст",
    section_title: str = "Раздел",
    category: str = "cards",
    title: str = "Документ",
    version: str | None = "1.0",
    updated_at: date = date(2024, 6, 1),
    similarity: float = 0.85,
) -> tuple:
    return (content, section_title, category, title, version, updated_at, similarity)


@pytest.fixture
def mock_connection():
    conn = MagicMock()
    cursor = MagicMock()
    conn.cursor.return_value.__enter__ = MagicMock(return_value=cursor)
    conn.cursor.return_value.__exit__ = MagicMock(return_value=False)
    return conn, cursor


class TestPgVectorChunkSearchRepository:

    def test_search_returns_retrieved_chunks(self, mock_connection):
        """Проверяет основной сценарий: строки из БД превращаются в список RetrievedChunk."""
        conn, cursor = mock_connection
        row = _make_row()
        cursor.fetchall.return_value = [row]
        repo = PgVectorChunkSearchRepository(conn)

        result = repo.search([0.1] * 384, top_k=5)

        assert len(result) == 1
        assert isinstance(result[0], RetrievedChunk)

    def test_search_maps_all_fields_correctly(self, mock_connection):
        """Проверяет, что каждое поле строки БД точно маппится в правильное поле RetrievedChunk."""
        conn, cursor = mock_connection
        row = _make_row(
            content="содержимое чанка",
            section_title="Блокировка",
            category="card_blocking",
            title="Инструкция по блокировке",
            version="2.1",
            updated_at=date(2025, 3, 15),
            similarity=0.92,
        )
        cursor.fetchall.return_value = [row]
        repo = PgVectorChunkSearchRepository(conn)

        chunk = repo.search([0.0] * 384, top_k=1)[0]

        assert chunk.content == "содержимое чанка"
        assert chunk.section_title == "Блокировка"
        assert chunk.category == "card_blocking"
        assert chunk.document_title == "Инструкция по блокировке"
        assert chunk.version == "2.1"
        assert chunk.updated_at == date(2025, 3, 15)
        assert chunk.score == pytest.approx(0.92)

    def test_search_passes_embedding_and_top_k_to_cursor(self, mock_connection):
        """Проверяет, что cursor.execute вызывается с правильными параметрами:
        эмбеддинг передаётся дважды (для ORDER BY и для SELECT) и top_k в конце."""
        conn, cursor = mock_connection
        cursor.fetchall.return_value = []
        repo = PgVectorChunkSearchRepository(conn)

        embedding = [0.5] * 384
        repo.search(embedding, top_k=10)

        cursor.execute.assert_called_once_with(_SEARCH_SQL, (embedding, embedding, 10))

    def test_search_returns_empty_list_when_no_rows(self, mock_connection):
        """Проверяет граничный случай: если БД вернула 0 строк, результат — пустой список."""
        conn, cursor = mock_connection
        cursor.fetchall.return_value = []
        repo = PgVectorChunkSearchRepository(conn)

        result = repo.search([0.1] * 384, top_k=5)

        assert result == []

    def test_search_returns_multiple_chunks_in_order(self, mock_connection):
        """Проверяет, что порядок строк из БД сохраняется в выходном списке."""
        conn, cursor = mock_connection
        rows = [
            _make_row(content="первый", similarity=0.95),
            _make_row(content="второй", similarity=0.80),
            _make_row(content="третий", similarity=0.70),
        ]
        cursor.fetchall.return_value = rows
        repo = PgVectorChunkSearchRepository(conn)

        result = repo.search([0.1] * 384, top_k=3)

        assert [c.content for c in result] == ["первый", "второй", "третий"]

    def test_search_handles_none_version(self, mock_connection):
        """Проверяет, что version=None (nullable поле в БД) корректно передаётся в RetrievedChunk."""
        conn, cursor = mock_connection
        cursor.fetchall.return_value = [_make_row(version=None)]
        repo = PgVectorChunkSearchRepository(conn)

        result = repo.search([0.1] * 384, top_k=1)

        assert result[0].version is None
