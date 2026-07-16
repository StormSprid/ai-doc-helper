from __future__ import annotations

import sys
import time

from ingestion.composition import build_answer_use_case


def main() -> None:
    """Собирает зависимости через composition root и выполняет полный цикл ответа."""
    if len(sys.argv) < 2:
        print('Usage: python -m ingestion.answer_main "your question"')
        sys.exit(1)

    question = sys.argv[1]

    print("Loading models...")
    use_case, connection = build_answer_use_case()

    try:
        started_at = time.perf_counter()
        result = use_case.execute(question)
        elapsed_seconds = time.perf_counter() - started_at

        print(f"\nQuestion: {question}")
        print(f"Latency: {elapsed_seconds:.3f}s")
        print(f"Faithfulness score: {result.grounding.faithfulness_score:.2f}\n")

        print("STATUS: ESCALATED\n" if result.escalated else "STATUS: ANSWERED\n")

        print(f"Answer:\n{result.answer_text}\n")

        if result.sources:
            print("Sources:")
            for chunk in result.sources:
                print(f"  - {chunk.document_title} (version {chunk.version}, updated {chunk.updated_at})")

        if result.grounding.statements:
            print("\nStatement-level attribution:")
            for s in result.grounding.statements:
                status = "OK" if s.is_supported else "NOT SUPPORTED"
                print(f"  [{status}] (similarity {s.similarity:.2f}) {s.statement}")
    finally:
        connection.close()


if __name__ == "__main__":
    main()
