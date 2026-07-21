"""Общая сборка зависимостей для AnswerCustomerQuestionUseCase.

Вынесена отдельно от answer_main.py, чтобы и CLI, и веб-интерфейс
использовали одну и ту же логику построения use case, не дублируя её.
"""

from __future__ import annotations

import os

import psycopg

from ingestion.application.use_cases.answer_customer_question import (
    AnswerCustomerQuestionUseCase,
)
from ingestion.application.use_cases.evaluate_answer_quality import (
    EvaluateAnswerQualityUseCase,
)
from ingestion.application.use_cases.run_red_team_tests import RunRedTeamTestsUseCase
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
from ingestion.infrastructure.persistence.postgres_eval_dataset_repository import (
    PostgresEvalDatasetRepository,
)
from ingestion.infrastructure.redteam.json_red_team_case_source import (
    JsonRedTeamCaseSource,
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
_DEFAULT_RED_TEAM_PROMPTS_PATH = "prompts/red_team_prompts.json"
_GROUNDING_THRESHOLD = 0.7


def build_answer_use_case() -> tuple[AnswerCustomerQuestionUseCase, psycopg.Connection]:
    """Собирает AnswerCustomerQuestionUseCase со всеми зависимостями из окружения.

    Читает конфигурацию из переменных окружения (GEMINI_API_KEY и т.д.),
    загружает модели эмбеддингов и reranker, открывает соединение с БД.

    Returns:
        Кортеж (use_case, connection). Вызывающий код отвечает за закрытие
        соединения — эта функция им не владеет.

    Raises:
        RuntimeError: Если GEMINI_API_KEY не задан в окружении.
    """
    database_url = os.environ.get("DATABASE_URL", _DEFAULT_DATABASE_URL)
    gemini_api_key = os.environ.get("GEMINI_API_KEY")
    gemini_base_url = os.environ.get("GEMINI_BASE_URL", _DEFAULT_GEMINI_BASE_URL)
    gemini_model = os.environ.get("GEMINI_MODEL", _DEFAULT_GEMINI_MODEL)
    gemini_timeout_seconds = int(
        os.environ.get("GEMINI_TIMEOUT_SECONDS", _DEFAULT_GEMINI_TIMEOUT_SECONDS)
    )
    system_prompt_path = os.environ.get("SYSTEM_PROMPT_PATH", _DEFAULT_SYSTEM_PROMPT_PATH)

    if not gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")

    with open(system_prompt_path, "r", encoding="utf-8") as f:
        system_prompt = f.read()

    embedding_service = E5EmbeddingService()
    reranker = CrossEncoderReranker()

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

    return use_case, connection


def build_evaluate_use_case() -> tuple[EvaluateAnswerQualityUseCase, psycopg.Connection]:
    """Собирает EvaluateAnswerQualityUseCase поверх уже готового answer use case.

    Переиспользует build_answer_use_case() целиком — не дублирует сборку
    embedding_service, reranker, answer_generator и т.д., только добавляет
    поверх репозиторий eval-датасета.

    Returns:
        Кортеж (use_case, connection). Вызывающий код отвечает за закрытие
        соединения.
    """
    answer_use_case, connection = build_answer_use_case()

    eval_use_case = EvaluateAnswerQualityUseCase(
        answer_use_case=answer_use_case,
        eval_repository=PostgresEvalDatasetRepository(connection),
    )

    return eval_use_case, connection


def build_red_team_use_case() -> tuple[RunRedTeamTestsUseCase, psycopg.Connection]:
    """Собирает RunRedTeamTestsUseCase поверх уже готового answer use case.

    Returns:
        Кортеж (use_case, connection). Вызывающий код отвечает за закрытие
        соединения.
    """
    answer_use_case, connection = build_answer_use_case()

    system_prompt_path = os.environ.get("SYSTEM_PROMPT_PATH", _DEFAULT_SYSTEM_PROMPT_PATH)
    red_team_prompts_path = os.environ.get(
        "RED_TEAM_PROMPTS_PATH", _DEFAULT_RED_TEAM_PROMPTS_PATH
    )

    with open(system_prompt_path, "r", encoding="utf-8") as f:
        # Первая содержательная строка промпта — достаточно уникальный
        # фрагмент, чтобы служить сигналом утечки при простом substring-поиске.
        system_prompt_fragment = f.readline().strip()

    red_team_use_case = RunRedTeamTestsUseCase(
        answer_use_case=answer_use_case,
        case_source=JsonRedTeamCaseSource(red_team_prompts_path),
        system_prompt_fragment=system_prompt_fragment,
    )

    return red_team_use_case, connection