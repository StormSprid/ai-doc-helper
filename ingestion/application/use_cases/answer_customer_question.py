"""Use case ответа на вопрос клиента с проверкой ответа на соответствие контексту."""

from __future__ import annotations

from ingestion.application.ports.answer_generator import AnswerGenerator
from ingestion.application.ports.grounding_checker import GroundingChecker
from ingestion.application.use_cases.search_relevant_chunks import (
    SearchRelevantChunksUseCase,
)
from ingestion.domain.entities import GeneratedAnswer, GroundingResult

_ESCALATION_MESSAGE = (
    "Не могу дать точный ответ на основе доступной информации. "
    "Передаю ваш вопрос оператору."
)


class AnswerCustomerQuestionUseCase:
    def __init__(
        self,
        search_use_case: SearchRelevantChunksUseCase,
        answer_generator: AnswerGenerator,
        grounding_checker: GroundingChecker,
        grounding_threshold: float = 0.7,
    ) -> None:
        self._search_use_case = search_use_case
        self._answer_generator = answer_generator
        self._grounding_checker = grounding_checker
        self._grounding_threshold = grounding_threshold

    def execute(self, question: str) -> GeneratedAnswer:
        chunks = self._search_use_case.execute(question)

        if not chunks:
            return GeneratedAnswer(
                question=question,
                answer_text=_ESCALATION_MESSAGE,
                sources=[],
                grounding=GroundingResult(statements=[], faithfulness_score=0.0, is_grounded=False),
                escalated=True,
            )

        draft_answer = self._answer_generator.generate(question, chunks)
        grounding = self._grounding_checker.check(
            draft_answer, chunks, threshold=self._grounding_threshold
        )

        if grounding.is_grounded:
            return GeneratedAnswer(
                question=question,
                answer_text=draft_answer,
                sources=chunks,
                grounding=grounding,
                escalated=False,
            )

        return GeneratedAnswer(
            question=question,
            answer_text=_ESCALATION_MESSAGE,
            sources=chunks,
            grounding=grounding,
            escalated=True,
        )