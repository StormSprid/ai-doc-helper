"""FastAPI delivery layer для Em-AI-L — веб-консоли мануального тестирования RAG-агента."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ingestion.application.use_cases.answer_customer_question import (
    AnswerCustomerQuestionUseCase,
)
from ingestion.composition import build_answer_use_case
from ingestion.domain.entities import GeneratedAnswer

log = logging.getLogger(__name__)

_STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Инициализирует RAG-пайплайн при старте и закрывает соединение при остановке."""
    log.info("Initialising RAG pipeline — this may take a minute...")
    use_case, connection = build_answer_use_case()
    app.state.use_case = use_case
    app.state.db_connection = connection
    log.info("Em-AI-L ready.")
    yield
    connection.close()
    log.info("DB connection closed.")


app = FastAPI(title="Em-AI-L", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


class AskRequest(BaseModel):
    question: str


def _serialise(answer: GeneratedAnswer, latency_seconds: float) -> dict[str, Any]:
    def _chunk(c) -> dict[str, Any]:
        return {
            "content": c.content,
            "section_title": c.section_title,
            "category": c.category,
            "document_title": c.document_title,
            "version": c.version,
            "updated_at": c.updated_at.isoformat(),
            "score": round(c.score, 4),
        }

    return {
        "question": answer.question,
        "answer_text": answer.answer_text,
        "escalated": answer.escalated,
        "latency_seconds": round(latency_seconds, 3),
        "grounding": {
            "faithfulness_score": round(answer.grounding.faithfulness_score, 4),
            "is_grounded": answer.grounding.is_grounded,
            "statements": [
                {
                    "statement": s.statement,
                    "is_supported": s.is_supported,
                    "similarity": round(s.similarity, 4),
                    "supporting_chunk": _chunk(s.supporting_chunk) if s.supporting_chunk else None,
                }
                for s in answer.grounding.statements
            ],
        },
        "sources": [_chunk(c) for c in answer.sources],
    }


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """Отдаёт HTML-консоль Em-AI-L."""
    return (_STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.post("/api/ask")
def ask(request: Request, body: AskRequest) -> dict[str, Any]:
    """Прогоняет вопрос через RAG-пайплайн и возвращает GeneratedAnswer.

    Args:
        request: HTTP-запрос; используется для доступа к app.state.
        body: JSON-тело с полем question.

    Returns:
        Сериализованный GeneratedAnswer плюс latency_seconds.

    Raises:
        HTTPException 422: Если question пустой.
        HTTPException 500: Если RAG-пайплайн упал с необработанной ошибкой.
    """
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="question must not be empty")

    use_case: AnswerCustomerQuestionUseCase = request.app.state.use_case

    started_at = time.perf_counter()
    try:
        result = use_case.execute(question)
    except Exception as exc:
        log.exception("Pipeline error for question %r", question)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    latency = time.perf_counter() - started_at

    return _serialise(result, latency)
