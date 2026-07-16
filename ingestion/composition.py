"""Composition root: сборка всех зависимостей AnswerCustomerQuestionUseCase."""

from __future__ import annotations

import logging
import os

import psycopg
from dotenv import load_dotenv

from ingestion.application.use_cases.answer_customer_question import (
    AnswerCustomerQuestionUseCase,
)
from ingestion.application.use_cases.search_relevant_chunks import (
    SearchRelevantChunksUseCase,
)
from ingestion.infrastructure.embeddings.e5_embedding_service import E5EmbeddingService
from ingestion.infrastructure.generation.gemini_answer_generator import (
    GeminiAnswerGenerator,
)
from ingestion.infrastructure.grounding.embedding_grounding_checker import (
    EmbeddingGroundingChecker,
)
from ingestion.infrastructure.reranking.cross_encoder_reranker import CrossEncoderReranker
from ingestion.infrastructure.search.pgvector_chunk_search_repository import (
    PgVectorChunkSearchRepository,
)

_DEFAULT_DATABASE_URL = "postgresql://rag_admin:rag_password@localhost:5432/smartbank_rag"
_DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_DEFAULT_GEMINI_MODEL = "gemini-flash-latest"
_DEFAULT_GEMINI_TIMEOUT_SECONDS = 30
_DEFAULT_SYSTEM_PROMPT_PATH = "prompts/answer_system_prompt.md"
_GROUNDING_THRESHOLD = 0.7

log = logging.getLogger(__name__)


def build_answer_use_case() -> tuple[AnswerCustomerQuestionUseCase, psycopg.Connection]:
    """Собирает AnswerCustomerQuestionUseCase со всеми зависимостями из окружения.

    Читает GEMINI_API_KEY, DATABASE_URL и т.д. из переменных окружения.
    Возвращает готовый use case и открытое соединение с БД — вызывающий код
    отвечает за его закрытие.

    Raises:
        RuntimeError: Если GEMINI_API_KEY не задан.
        OSError: Если файл system prompt не найден.
        psycopg.OperationalError: Если подключение к БД не удалось.
    """
    load_dotenv()

    gemini_api_key = os.environ.get("GEMINI_API_KEY")
    if not gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")

    database_url = os.environ.get("DATABASE_URL", _DEFAULT_DATABASE_URL)
    gemini_base_url = os.environ.get("GEMINI_BASE_URL", _DEFAULT_GEMINI_BASE_URL)
    gemini_model = os.environ.get("GEMINI_MODEL", _DEFAULT_GEMINI_MODEL)
    gemini_timeout_seconds = int(
        os.environ.get("GEMINI_TIMEOUT_SECONDS", _DEFAULT_GEMINI_TIMEOUT_SECONDS)
    )
    system_prompt_path = os.environ.get("SYSTEM_PROMPT_PATH", _DEFAULT_SYSTEM_PROMPT_PATH)

    with open(system_prompt_path, "r", encoding="utf-8") as f:
        system_prompt = f.read()

    log.info("Loading embedding model and reranker...")
    embedding_service = E5EmbeddingService()
    reranker = CrossEncoderReranker()

    log.info("Connecting to database at %s...", database_url)
    connection = psycopg.connect(database_url)

    search_use_case = SearchRelevantChunksUseCase(
        embedding_service=embedding_service,
        search_repository=PgVectorChunkSearchRepository(connection),
        reranker=reranker,
    )

    answer_generator = GeminiAnswerGenerator(
        api_key=gemini_api_key,
        model=gemini_model,
        base_url=gemini_base_url,
        timeout_seconds=gemini_timeout_seconds,
        system_prompt=system_prompt,
    )

    use_case = AnswerCustomerQuestionUseCase(
        search_use_case=search_use_case,
        answer_generator=answer_generator,
        grounding_checker=EmbeddingGroundingChecker(embedding_service),
        grounding_threshold=_GROUNDING_THRESHOLD,
    )

    log.info("RAG pipeline assembled.")
    return use_case, connection
