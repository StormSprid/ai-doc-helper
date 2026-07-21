"""Реализация EvalDatasetRepository поверх PostgreSQL."""

from __future__ import annotations

from psycopg import Connection

from ingestion.application.ports.eval_dataset_repository import EvalDatasetRepository
from ingestion.domain.entities import EvalQuestion

_FETCH_SQL = """
    SELECT question, expected_answer, source_chunk_id
    FROM eval_dataset
    WHERE is_validated = true AND category = 'normal'
    ORDER BY created_at
"""


class PostgresEvalDatasetRepository(EvalDatasetRepository):
    """Читает провалидированные вопросы golden set из таблицы eval_dataset."""

    def __init__(self, connection: Connection) -> None:
        """Инициализирует репозиторий открытым соединением с БД.

        Args:
            connection: Открытое psycopg (v3) соединение. Репозиторий не
                владеет его жизненным циклом.
        """
        self._connection = connection

    def fetch_validated_questions(self) -> list[EvalQuestion]:
        """Возвращает провалидированные вопросы категории normal.

        Returns:
            Список EvalQuestion, отсортированный по дате создания.
        """
        with self._connection.cursor() as cursor:
            cursor.execute(_FETCH_SQL)
            rows = cursor.fetchall()

        return [
            EvalQuestion(question=question, expected_answer=expected_answer, source_chunk_id=source_chunk_id)
            for question, expected_answer, source_chunk_id in rows
        ]