from __future__ import annotations

import psycopg
from pgvector.psycopg import register_vector

from ingestion.application.ports.document_repository import DocumentRepository
from ingestion.domain.entities import Document

_INSERT_DOCUMENT_SQL = """
    INSERT INTO documents (title, category, doc_type, version, updated_at, raw_content)
    VALUES (%s, %s, %s, %s, %s, %s)
    RETURNING id
"""

_INSERT_CHUNK_SQL = """
    INSERT INTO chunks (document_id, section_title, content, chunk_index, embedding)
    VALUES (%s, %s, %s, %s, %s)
"""


class PostgresDocumentRepository(DocumentRepository):
    """Сохраняет документы и чанки в PostgreSQL с расширением pgvector."""

    def __init__(self, connection: psycopg.Connection) -> None:
        self._connection = connection

    def save(self, document: Document) -> None:
        """Сохраняет документ и все его чанки в рамках одной транзакции.

        Raises:
            ValueError: Если хотя бы у одного чанка не заполнен embedding.
        """
        for chunk in document.chunks:
            if chunk.embedding is None:
                raise ValueError(
                    f"Чанк '{chunk.section_title}' сохраняется без эмбеддинга"
                )

        with self._connection.cursor() as cursor:
            cursor.execute(
                _INSERT_DOCUMENT_SQL,
                (
                    document.title,
                    document.category,
                    document.doc_type,
                    document.version,
                    document.updated_at,
                    document.raw_content,
                ),
            )
            document_id = cursor.fetchone()[0]

            for chunk in document.chunks:
                cursor.execute(
                    _INSERT_CHUNK_SQL,
                    (
                        document_id,
                        chunk.section_title,
                        chunk.content,
                        chunk.chunk_index,
                        chunk.embedding,
                    ),
                )

        self._connection.commit()
