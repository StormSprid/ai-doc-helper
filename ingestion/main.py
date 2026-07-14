from __future__ import annotations

import os

import psycopg
from pgvector.psycopg import register_vector

from ingestion.application.use_cases.ingest_documents import IngestDocumentsUseCase
from ingestion.infrastructure.embeddings.e5_embedding_service import E5EmbeddingService
from ingestion.infrastructure.parsers.regex_document_parser import RegexDocumentParser
from ingestion.infrastructure.persistence.postgres_document_repository import (
    PostgresDocumentRepository,
)
from ingestion.infrastructure.sources.filesystem_source import FileSystemDocumentSource

_DEFAULT_DATABASE_URL = "postgresql://rag_admin:rag_password@localhost:5432/smartbank_rag"


def main() -> None:
    data_dir = os.environ.get("DATA_DIR", "data")
    database_url = os.environ.get("DATABASE_URL", _DEFAULT_DATABASE_URL)

    print("Loading embedding model...")
    embedding_service = E5EmbeddingService()

    print("Connecting to DB...")
    connection = psycopg.connect(database_url)
    register_vector(connection)

    try:
        use_case = IngestDocumentsUseCase(
            source=FileSystemDocumentSource(data_dir),
            parser=RegexDocumentParser(),
            embedding_service=embedding_service,
            repository=PostgresDocumentRepository(connection),
        )

        summary = use_case.execute()

        print(f"\nDocuments processed: {summary.documents_processed}")
        print(f"Chunks indexed:      {summary.chunks_indexed}")
        if summary.skipped_files:
            print(f"Files skipped:       {len(summary.skipped_files)}")
            for filepath in summary.skipped_files:
                print(f"  - {filepath}")
    finally:
        connection.close()


if __name__ == "__main__":
    main()
