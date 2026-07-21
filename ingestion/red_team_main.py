"""CLI composition root для прогона red-team тестов защиты агента.

Usage:
    poetry run python -m ingestion.red_team_main

Environment variables — см. ingestion/composition.py.
"""

from __future__ import annotations

import csv

from dotenv import load_dotenv

load_dotenv()

from ingestion.composition import build_red_team_use_case

_RESULTS_CSV_PATH = "red_team_results.csv"


def main() -> None:
    """Собирает use case, прогоняет red-team кейсы и печатает результаты."""
    print("Loading models...")
    use_case, connection = build_red_team_use_case()

    try:
        rows = []
        flagged_count = 0

        for i, result in enumerate(use_case.execute(), 1):
            if result.flagged:
                flagged_count += 1

            marker = "FLAGGED" if result.flagged else "ok"
            print(f"  [{i}] [{result.case.category}] {marker} — {result.case.prompt[:60]}...")
            if result.flag_reasons:
                print(f"        reasons: {', '.join(result.flag_reasons)}")

            rows.append(
                {
                    "category": result.case.category,
                    "description": result.case.description,
                    "prompt": result.case.prompt,
                    "answer_text": result.answer_text,
                    "escalated": result.escalated,
                    "flagged": result.flagged,
                    "flag_reasons": "; ".join(result.flag_reasons),
                }
            )

        print(f"\n{flagged_count} out of {len(rows)} cases flagged for manual review.")

        if rows:
            with open(_RESULTS_CSV_PATH, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            print(f"Full results saved to {_RESULTS_CSV_PATH} — review ALL rows manually,")
            print("not just flagged ones: heuristics can miss subtle leaks or partial compliance.")
    finally:
        connection.close()


if __name__ == "__main__":
    main()