"""CLI composition root для прогона eval-датасета через полный пайплайн.

Usage:
    poetry run python -m ingestion.eval_main

Environment variables — см. ingestion/composition.py.
"""

from __future__ import annotations

import csv

from dotenv import load_dotenv

load_dotenv()

from ingestion.composition import build_evaluate_use_case

_RESULTS_CSV_PATH = "eval_results.csv"


def main() -> None:
    """Собирает use case, прогоняет golden set, печатает метрики и сохраняет CSV."""
    print("Loading models...")
    use_case, connection = build_evaluate_use_case()

    try:
        results = []
        i = 0

        for result in use_case.execute():
            i += 1
            if result.error is not None:
                print(f"  [{i}] ERROR: {result.error}")
                continue

            results.append(result)
            status = "ESCALATED" if result.escalated else "OK"
            hit_marker = "hit@1" if result.top1_hit else ("hit" if result.any_hit else "MISS")
            print(
                f"  [{i}] {status} | {hit_marker} | "
                f"faithfulness={result.faithfulness_score:.2f} | {result.latency_seconds:.1f}s"
            )

        if not results:
            print("\nNo results collected — check that eval_dataset has validated rows.")
            return

        summary = use_case.summarize(results)
        print("\n" + "=" * 50)
        print("SUMMARY")
        print("=" * 50)
        print(f"Questions evaluated:      {summary.n}")
        print(f"Retrieval hit rate @1:    {summary.top1_hit_rate:.1%}")
        print(f"Retrieval hit rate @topK: {summary.any_hit_rate:.1%}")
        print(f"Avg faithfulness score:   {summary.avg_faithfulness:.2f}")
        print(f"Escalation rate:          {summary.escalation_rate:.1%}")
        print(f"Avg latency:              {summary.avg_latency_seconds:.1f}s")

        with open(_RESULTS_CSV_PATH, "w", newline="", encoding="utf-8") as f:
            fieldnames = list(results[0].__dict__.keys())
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(r.__dict__ for r in results)
        print(f"\nPer-question results saved to {_RESULTS_CSV_PATH}")
    finally:
        connection.close()


if __name__ == "__main__":
    main()