"""Реализация ChunkSearchRepository поверх PostgreSQL с pgvector."""

from __future__ import annotations

from psycopg import Connection

from ingestion.application.ports.chunk_search_repository import ChunkSearchRepository
from ingestion.domain.entities import RetrievedChunk

_SEARCH_SQL = """
    SELECT
        c.id,
        c.content,
        c.section_title,
        d.category,
        d.title,
        d.version,
        d.updated_at,
        1 - (c.embedding <=> %s::vector) AS similarity
    FROM chunks c
    JOIN documents d ON c.document_id = d.id
    WHERE d.is_active = true
    ORDER BY c.embedding <=> %s::vector
    LIMIT %s
"""


class PgVectorChunkSearchRepository(ChunkSearchRepository):
    """Ищет чанки по косинусной близости через расширение pgvector."""

    def __init__(self, connection: Connection) -> None:
        self._connection = connection

    def search(self, query_embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        with self._connection.cursor() as cursor:
            cursor.execute(_SEARCH_SQL, (query_embedding, query_embedding, top_k))
            rows = cursor.fetchall()

        return [
            RetrievedChunk(
                id=chunk_id,
                content=content,
                section_title=section_title,
                category=category,
                document_title=document_title,
                version=version,
                updated_at=updated_at,
                score=similarity,
            )
            for chunk_id, content, section_title, category, document_title, version, updated_at, similarity in rows
        ]