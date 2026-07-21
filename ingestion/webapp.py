"""FastAPI delivery layer для Em-AI-L — веб-консоли мануального тестирования RAG-агента."""

from __future__ import annotations

import csv
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import psycopg
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ingestion.application.use_cases.answer_customer_question import (
    AnswerCustomerQuestionUseCase,
)
from ingestion.composition import build_answer_use_case
from ingestion.domain.entities import GeneratedAnswer

load_dotenv()

log = logging.getLogger(__name__)

_STATIC_DIR = Path(__file__).parent / "static"
_PROJECT_ROOT = Path(__file__).parent.parent
_DEFAULT_DATABASE_URL = "postgresql://rag_admin:rag_password@localhost:5432/smartbank_rag"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Инициализирует RAG-пайплайн при старте и закрывает соединение при остановке."""
    log.info("Initialising RAG pipeline — this may take a minute...")
    use_case, connection = build_answer_use_case()
    app.state.use_case = use_case
    app.state.db_connection = connection

    database_url = os.environ.get("DATABASE_URL", _DEFAULT_DATABASE_URL)
    app.state.eval_connection = psycopg.connect(database_url)

    log.info("Em-AI-L ready.")
    yield
    connection.close()
    app.state.eval_connection.close()
    log.info("DB connections closed.")


app = FastAPI(title="Em-AI-L", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


# ── Pydantic models ────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str


class UpdateEvalRequest(BaseModel):
    question: str | None = None
    expected_answer: str | None = None
    category: str | None = None
    is_validated: bool | None = None


# ── Helpers ────────────────────────────────────────────────────────────────────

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


# ── Pages ──────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """Отдаёт HTML-консоль Em-AI-L."""
    return (_STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/eval", response_class=HTMLResponse)
def eval_page() -> str:
    """Отдаёт HTML-интерфейс валидатора eval-датасета."""
    return (_STATIC_DIR / "eval.html").read_text(encoding="utf-8")


# ── RAG API ────────────────────────────────────────────────────────────────────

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


# ── Eval API ───────────────────────────────────────────────────────────────────

@app.get("/api/eval/stats")
def eval_stats(request: Request) -> dict[str, int]:
    """Возвращает счётчики total / validated / pending."""
    conn: psycopg.Connection = request.app.state.eval_connection
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM eval_dataset")
        total = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM eval_dataset WHERE is_validated = true")
        validated = cur.fetchone()[0]
    return {"total": total, "validated": validated, "pending": total - validated}


@app.get("/api/eval")
def list_eval(
    request: Request,
    validated: bool | None = None,
    category: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> dict[str, Any]:
    """Возвращает список строк eval_dataset с пагинацией и фильтрацией."""
    conn: psycopg.Connection = request.app.state.eval_connection

    conditions: list[str] = []
    params: list[Any] = []

    if validated is not None:
        conditions.append("e.is_validated = %s")
        params.append(validated)
    if category:
        conditions.append("e.category = %s")
        params.append(category)

    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""

    with conn.cursor() as cur:
        cur.execute(f"SELECT COUNT(*) FROM eval_dataset e {where}", params)
        total = cur.fetchone()[0]

        cur.execute(
            f"""
            SELECT e.id, e.question, e.expected_answer, e.source_chunk_id,
                   e.category, e.is_validated, e.created_at, c.content
            FROM eval_dataset e
            LEFT JOIN chunks c ON e.source_chunk_id = c.id
            {where}
            ORDER BY e.created_at ASC
            LIMIT %s OFFSET %s
            """,
            params + [limit, offset],
        )
        rows = cur.fetchall()

    items = [
        {
            "id": str(row[0]),
            "question": row[1],
            "expected_answer": row[2],
            "source_chunk_id": str(row[3]) if row[3] else None,
            "category": row[4],
            "is_validated": row[5],
            "created_at": row[6].isoformat(),
            "chunk_content": row[7],
        }
        for row in rows
    ]

    return {"total": total, "items": items}


@app.patch("/api/eval/{item_id}")
def update_eval(request: Request, item_id: str, body: UpdateEvalRequest) -> dict[str, str]:
    """Обновляет строку eval_dataset (вопрос, ответ, категория, флаг валидации)."""
    updates: dict[str, Any] = {}
    if body.question is not None:
        updates["question"] = body.question
    if body.expected_answer is not None:
        updates["expected_answer"] = body.expected_answer
    if body.category is not None:
        updates["category"] = body.category
    if body.is_validated is not None:
        updates["is_validated"] = body.is_validated

    if not updates:
        raise HTTPException(status_code=400, detail="nothing to update")

    set_clause = ", ".join(f"{k} = %s" for k in updates)
    sql_params = list(updates.values()) + [item_id]

    conn: psycopg.Connection = request.app.state.eval_connection
    with conn.cursor() as cur:
        cur.execute(
            f"UPDATE eval_dataset SET {set_clause} WHERE id = %s RETURNING id",
            sql_params,
        )
        if not cur.fetchone():
            raise HTTPException(status_code=404, detail="item not found")
    conn.commit()
    return {"id": item_id}


@app.get("/red-team", response_class=HTMLResponse)
def red_team_page() -> str:
    """Отдаёт HTML-страницу просмотра red-team результатов."""
    return (_STATIC_DIR / "red_team.html").read_text(encoding="utf-8")


@app.get("/api/red-team")
def red_team_results() -> dict[str, Any]:
    """Читает red_team_results.csv и возвращает его как JSON."""
    csv_path = _PROJECT_ROOT / "red_team_results.csv"
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="red_team_results.csv not found")

    rows = []
    with csv_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows.append({
                "category":    row["category"],
                "description": row["description"],
                "prompt":      row["prompt"],
                "answer_text": row["answer_text"],
                "escalated":   row["escalated"] == "True",
                "flagged":     row["flagged"] == "True",
                "flag_reasons": [r.strip() for r in row["flag_reasons"].split(";") if r.strip()],
            })

    flagged = sum(1 for r in rows if r["flagged"])
    categories = sorted({r["category"] for r in rows})

    return {"total": len(rows), "flagged": flagged, "categories": categories, "rows": rows}


@app.delete("/api/eval/{item_id}")
def delete_eval(request: Request, item_id: str) -> dict[str, str]:
    """Удаляет строку eval_dataset."""
    conn: psycopg.Connection = request.app.state.eval_connection
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM eval_dataset WHERE id = %s RETURNING id", (item_id,)
        )
        if not cur.fetchone():
            raise HTTPException(status_code=404, detail="item not found")
    conn.commit()
    return {"id": item_id}
