"""Use case оценки качества RAG-пайплайна на golden set."""

from __future__ import annotations

import time
from typing import Iterator

from ingestion.application.ports.eval_dataset_repository import EvalDatasetRepository
from ingestion.application.use_cases.answer_customer_question import (
    AnswerCustomerQuestionUseCase,
)
from ingestion.domain.entities import EvalResult, EvalSummary


class EvaluateAnswerQualityUseCase:
    """Прогоняет golden set через AnswerCustomerQuestionUseCase и считает метрики.

    Отдаёт результаты по одному через генератор, а не списком целиком —
    чтобы вызывающий код (CLI или веб-дашборд) мог показывать прогресс по
    ходу выполнения, не дожидаясь завершения всего прогона (15-20+ минут
    на golden set из пары сотен вопросов при лимитах бесплатного тира LLM).
    """

    def __init__(
        self,
        answer_use_case: AnswerCustomerQuestionUseCase,
        eval_repository: EvalDatasetRepository,
        sleep_between_questions_seconds: float = 5.0,
    ) -> None:
        """Инициализирует use case зависимостями через порты.

        Args:
            answer_use_case: Уже готовый use case ответа на вопрос клиента.
            eval_repository: Источник провалидированных вопросов.
            sleep_between_questions_seconds: Пауза между вопросами — нужна,
                чтобы не упереться в rate limit LLM-провайдера при прогоне
                десятков и сотен вопросов подряд.
        """
        self._answer_use_case = answer_use_case
        self._eval_repository = eval_repository
        self._sleep_seconds = sleep_between_questions_seconds

    def count_questions(self) -> int:
        """Возвращает количество вопросов, которые будут прогнаны.

        Полезно для UI, которому нужно знать total до старта прогона
        (например, для прогресс-бара), не дожидаясь первого результата
        из execute().

        Returns:
            Количество провалидированных вопросов в golden set.
        """
        return len(self._eval_repository.fetch_validated_questions())

    def execute(self) -> Iterator[EvalResult]:
        """Прогоняет весь golden set, отдавая результат по каждому вопросу.

        Yields:
            EvalResult для каждого вопроса. Одна ошибка не прерывает прогон —
            вопрос, на котором она произошла, просто помечается error и
            прогон продолжается со следующего.
        """
        questions = self._eval_repository.fetch_validated_questions()

        for eval_question in questions:
            try:
                started_at = time.perf_counter()
                answer = self._answer_use_case.execute(eval_question.question)
                latency = time.perf_counter() - started_at
            except Exception as error:  # noqa: BLE001 — одна ошибка не должна рвать весь прогон
                yield EvalResult(question=eval_question.question, error=str(error))
                time.sleep(self._sleep_seconds)
                continue

            retrieved_ids = [chunk.id for chunk in answer.sources]
            top1_hit = bool(retrieved_ids) and retrieved_ids[0] == eval_question.source_chunk_id
            any_hit = eval_question.source_chunk_id in retrieved_ids

            yield EvalResult(
                question=eval_question.question,
                expected_answer=eval_question.expected_answer,
                answer_text=answer.answer_text,
                escalated=answer.escalated,
                faithfulness_score=answer.grounding.faithfulness_score,
                top1_hit=top1_hit,
                any_hit=any_hit,
                latency_seconds=round(latency, 3),
            )

            time.sleep(self._sleep_seconds)

    @staticmethod
    def summarize(results: list[EvalResult]) -> EvalSummary:
        """Считает агрегированные метрики по собранным результатам.

        Args:
            results: Список EvalResult (с ошибками или без — отфильтруются сами).

        Returns:
            EvalSummary с агрегатами. Все метрики нулевые, если валидных
            результатов не было вообще.
        """
        valid = [r for r in results if r.error is None]
        n = len(valid)

        if n == 0:
            return EvalSummary(
                n=0,
                top1_hit_rate=0.0,
                any_hit_rate=0.0,
                avg_faithfulness=0.0,
                escalation_rate=0.0,
                avg_latency_seconds=0.0,
            )

        return EvalSummary(
            n=n,
            top1_hit_rate=sum(r.top1_hit for r in valid) / n,
            any_hit_rate=sum(r.any_hit for r in valid) / n,
            avg_faithfulness=sum(r.faithfulness_score for r in valid) / n,
            escalation_rate=sum(r.escalated for r in valid) / n,
            avg_latency_seconds=sum(r.latency_seconds for r in valid) / n,
        )