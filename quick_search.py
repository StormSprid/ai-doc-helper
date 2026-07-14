from __future__ import annotations

import os
import sys

import psycopg
from sentence_transformers import SentenceTransformer

DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql://rag_admin:rag_password@localhost:5432/smartbank_rag",
)
TOP_K = 1


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python quick_search.py "your question"')
        sys.exit(1)

    question = sys.argv[1]

    print("Loading embedding model...")
    model = SentenceTransformer("intfloat/multilingual-e5-small")

    query_embedding = model.encode(f"query: {question}", normalize_embeddings=True).tolist()

    conn = psycopg.connect(DATABASE_URL)
    cur = conn.cursor()

    cur.execute(
        """
        SELECT
            d.category,
            d.title,
            c.section_title,
            c.content,
            1 - (c.embedding <=> %s::vector) AS similarity
        FROM chunks c
        JOIN documents d ON c.document_id = d.id
        ORDER BY c.embedding <=> %s::vector
        LIMIT %s
        """,
        (query_embedding, query_embedding, TOP_K),
    )

    print(f"\nQuestion: {question}\n")
    print(f"Top-{TOP_K} relevant chunks:\n")

    for i, (category, title, section_title, content, similarity) in enumerate(cur.fetchall(), 1):
        print(f"{i}. [{category}] {title} - {section_title}")
        print(f"   similarity: {similarity:.3f}")
        print(f"   {content[:200]}...\n")

    cur.close()
    conn.close()


if __name__ == "__main__":
    main()