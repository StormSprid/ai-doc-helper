from __future__ import annotations

import os
import sys
import time

import psycopg

from ingestion.application.use_cases.search_relevant_chunks import (
    SearchRelevantChunksUseCase,
)
from ingestion.infrastructure.embeddings.e5_embedding_service import E5EmbeddingService
from ingestion.infrastructure.reranking.cross_encoder_reranker import CrossEncoderReranker
from ingestion.infrastructure.search.pgvector_chunk_search_repository import (
    PgVectorChunkSearchRepository,
)

_DEFAULT_DATABASE_URL = "postgresql://rag_admin:rag_password@localhost:5432/smartbank_rag"
_CANDIDATE_POOL_SIZE = 20
_TOP_K = 5


def main() -> None:
    """Собирает зависимости через порты и выполняет поиск по вопросу из argv."""
    if len(sys.argv) < 2:
        print('Usage: python -m ingestion.search_main "your question"')
        sys.exit(1)

    question = sys.argv[1]
    database_url = os.environ.get("DATABASE_URL", _DEFAULT_DATABASE_URL)

    print("Loading models...")
    embedding_service = E5EmbeddingService()
    reranker = CrossEncoderReranker()

    print("Connecting to DB...")
    connection = psycopg.connect(database_url)

    try:
        use_case = SearchRelevantChunksUseCase(
            embedding_service=embedding_service,
            search_repository=PgVectorChunkSearchRepository(connection),
            reranker=reranker,
        )

        started_at = time.perf_counter()
        results = use_case.execute(
            question, candidate_pool_size=_CANDIDATE_POOL_SIZE, top_k=_TOP_K
        )
        elapsed_seconds = time.perf_counter() - started_at

        print(f"\nQuestion: {question}\n")
        print(f"Latency: {elapsed_seconds:.3f}s\n")

        if not results:
            print("No relevant chunks found.")
            return

        for i, chunk in enumerate(results, 1):
            print(f"{i}. [{chunk.category}] {chunk.document_title} - {chunk.section_title}")
            print(f"   version: {chunk.version}, updated_at: {chunk.updated_at}")
            print(f"   score: {chunk.score:.3f}")
            print(f"   {chunk.content[:200]}...\n")
    finally:
        connection.close()


if __name__ == "__main__":
    main()