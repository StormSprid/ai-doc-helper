"""Прогоняет валидированный eval-датасет через AnswerCustomerQuestionUseCase
и считает метрики качества.

Метрики:
    - retrieval hit rate @ top-1 и @ top-k: нашёл ли retrieval именно тот
      чанк, из которого составлен вопрос
    - средний faithfulness score
    - escalation rate: как часто система эскалирует вопросы категории
      normal (в идеале — низко, раз на них есть прямой ответ в базе)
    - средняя латентность

Сохраняет построчный результат в eval_results.csv для разбора конкретных
провалов, не только агрегаты.

Это одноразовый dev-инструмент, не часть production RAG-пайплайна.

Usage:
    poetry run python run_eval.py

Environment variables — см. ingestion/composition.py.
"""

from __future__ import annotations

import csv
import time

from dotenv import load_dotenv

load_dotenv()

from ingestion.composition import build_answer_use_case

_SLEEP_BETWEEN_QUESTIONS_SECONDS = 5  # тот же лимит бесплатного тира Gemini: 15 RPM
_RESULTS_CSV_PATH = "eval_results.csv"


def fetch_validated_questions(connection) -> list[tuple]:
    """Достаёт провалидированные вопросы категории normal из eval_dataset.

    Args:
        connection: Открытое соединение с БД.

    Returns:
        Список кортежей (question, expected_answer, source_chunk_id).
    """
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT question, expected_answer, source_chunk_id
            FROM eval_dataset
            WHERE is_validated = true AND category = 'normal'
            ORDER BY created_at
            """
        )
        return cursor.fetchall()


def main() -> None:
    """Прогоняет все валидированные вопросы и печатает агрегированные метрики."""
    print("Loading models...")
    use_case, connection = build_answer_use_case()

    try:
        questions = fetch_validated_questions(connection)
        print(f"Found {len(questions)} validated questions.\n")

        if not questions:
            print("Nothing to evaluate — validate some rows in eval_dataset first.")
            return

        results = []

        for i, (question, expected_answer, source_chunk_id) in enumerate(questions, 1):
            try:
                started_at = time.perf_counter()
                answer = use_case.execute(question)
                latency = time.perf_counter() - started_at
            except Exception as error:
                print(f"  [{i}/{len(questions)}] ERROR: {error}")
                time.sleep(_SLEEP_BETWEEN_QUESTIONS_SECONDS)
                continue

            retrieved_ids = [chunk.id for chunk in answer.sources]
            top1_hit = bool(retrieved_ids) and retrieved_ids[0] == source_chunk_id
            any_hit = source_chunk_id in retrieved_ids

            results.append(
                {
                    "question": question,
                    "expected_answer": expected_answer,
                    "answer_text": answer.answer_text,
                    "escalated": answer.escalated,
                    "faithfulness_score": answer.grounding.faithfulness_score,
                    "top1_hit": top1_hit,
                    "any_hit": any_hit,
                    "latency_seconds": round(latency, 3),
                }
            )

            status = "ESCALATED" if answer.escalated else "OK"
            hit_marker = "hit@1" if top1_hit else ("hit" if any_hit else "MISS")
            print(
                f"  [{i}/{len(questions)}] {status} | {hit_marker} | "
                f"faithfulness={answer.grounding.faithfulness_score:.2f} | {latency:.1f}s"
            )

            time.sleep(_SLEEP_BETWEEN_QUESTIONS_SECONDS)

        _print_summary(results)
        _save_csv(results)
    finally:
        connection.close()


def _print_summary(results: list[dict]) -> None:
    """Печатает агрегированные метрики по всем прогнанным вопросам."""
    if not results:
        print("\nNo results collected (all requests failed).")
        return

    n = len(results)
    top1_hit_rate = sum(r["top1_hit"] for r in results) / n
    any_hit_rate = sum(r["any_hit"] for r in results) / n
    avg_faithfulness = sum(r["faithfulness_score"] for r in results) / n
    escalation_rate = sum(r["escalated"] for r in results) / n
    avg_latency = sum(r["latency_seconds"] for r in results) / n

    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    print(f"Questions evaluated:      {n}")
    print(f"Retrieval hit rate @1:    {top1_hit_rate:.1%}")
    print(f"Retrieval hit rate @topK: {any_hit_rate:.1%}")
    print(f"Avg faithfulness score:   {avg_faithfulness:.2f}")
    print(f"Escalation rate:          {escalation_rate:.1%}  (ожидается низкий, это category=normal)")
    print(f"Avg latency:              {avg_latency:.1f}s")


def _save_csv(results: list[dict]) -> None:
    """Сохраняет построчные результаты в CSV для разбора конкретных провалов."""
    with open(_RESULTS_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nPer-question results saved to {_RESULTS_CSV_PATH}")


if __name__ == "__main__":
    main()