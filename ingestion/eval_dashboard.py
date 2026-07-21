"""Web composition root — дашборд для запуска и отслеживания прогона eval-датасета.

Прогон выполняется в фоновом потоке (use_case.execute() — синхронный
генератор), чтобы не блокировать веб-сервер на 15-20+ минут. Фронтенд
опрашивает /api/status каждые несколько секунд.

Это delivery-слой поверх EvaluateAnswerQualityUseCase — вся бизнес-логика
(прогон, подсчёт метрик) находится в application-слое, здесь только HTTP
и управление фоновым потоком.

Usage:
    poetry run uvicorn ingestion.eval_dashboard:app --reload
    Открыть http://localhost:8000
"""

from __future__ import annotations

import dataclasses
import threading
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

from ingestion.composition import build_evaluate_use_case

app = FastAPI()

_HTML_PATH = Path(__file__).parent / "static" / "eval_dashboard.html"

_state: dict = {
    "status": "idle",  # idle | running | done | error
    "processed": 0,
    "total": 0,
    "results": [],
    "summary": None,
    "error": None,
}
_lock = threading.Lock()


def _run_in_background() -> None:
    """Выполняет прогон в фоновом потоке, обновляя общее состояние по ходу."""
    try:
        use_case, connection = build_evaluate_use_case()
    except RuntimeError as error:
        with _lock:
            _state["status"] = "error"
            _state["error"] = str(error)
        return

    try:
        with _lock:
            _state["total"] = use_case.count_questions()

        results = []
        for result in use_case.execute():
            with _lock:
                _state["processed"] += 1
                if result.error is None:
                    results.append(result)
                # Храним только последние 20 результатов в live-ленте,
                # чтобы не раздувать ответ /api/status на больших датасетах.
                _state["results"] = [dataclasses.asdict(r) for r in results[-20:]]

        summary = type(use_case).summarize(results)
        with _lock:
            _state["summary"] = dataclasses.asdict(summary)
            _state["status"] = "done"
    finally:
        connection.close()


@app.post("/api/start")
def start_eval() -> JSONResponse:
    """Запускает прогон в фоновом потоке, если он ещё не идёт."""
    with _lock:
        if _state["status"] == "running":
            return JSONResponse({"started": False, "reason": "already running"})
        _state.update(status="running", processed=0, total=0, results=[], summary=None, error=None)

    thread = threading.Thread(target=_run_in_background, daemon=True)
    thread.start()
    return JSONResponse({"started": True})


@app.get("/api/status")
def get_status() -> JSONResponse:
    """Возвращает текущее состояние прогона для опроса фронтендом."""
    with _lock:
        return JSONResponse(dict(_state))


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """Отдаёт страницу дашборда из static/eval_dashboard.html."""
    return _HTML_PATH.read_text(encoding="utf-8")