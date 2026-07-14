from __future__ import annotations

import pytest


def _table_exists(cur, table: str) -> bool:
    cur.execute(
        "SELECT EXISTS (SELECT 1 FROM information_schema.tables "
        "WHERE table_schema = 'public' AND table_name = %s)",
        (table,),
    )
    return cur.fetchone()[0]


def _extension_exists(cur, ext: str) -> bool:
    cur.execute(
        "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = %s)", (ext,)
    )
    return cur.fetchone()[0]


def _index_exists(cur, index: str) -> bool:
    cur.execute(
        "SELECT EXISTS (SELECT 1 FROM pg_indexes WHERE indexname = %s)", (index,)
    )
    return cur.fetchone()[0]


def _column_exists(cur, table: str, column: str) -> bool:
    cur.execute(
        "SELECT EXISTS (SELECT 1 FROM information_schema.columns "
        "WHERE table_name = %s AND column_name = %s)",
        (table, column),
    )
    return cur.fetchone()[0]

class TestExtensions:
    def test_vector_extension_installed(self, cur):
        assert _extension_exists(cur, "vector"), "Расширение pgvector не установлено"

    def test_pgcrypto_extension_installed(self, cur):
        assert _extension_exists(cur, "pgcrypto"), "Расширение pgcrypto не установлено"


class TestTablesExist:
    @pytest.mark.parametrize("table", [
        "documents",
        "chunks",
        "conversations",
        "messages",
        "feedback",
        "eval_dataset",
    ])
    def test_table_exists(self, cur, table):
        assert _table_exists(cur, table), f"Таблица '{table}' не найдена"

class TestTableSchema:
    @pytest.mark.parametrize("column", [
        "id", "title", "category", "doc_type", "version",
        "updated_at", "is_active", "raw_content", "created_at",
    ])
    def test_documents_columns(self, cur, column):
        assert _column_exists(cur, "documents", column), \
            f"Колонка 'documents.{column}' не найдена"

    @pytest.mark.parametrize("column", [
        "id", "document_id", "section_title", "content",
        "chunk_index", "embedding", "created_at", "content_tsv",
    ])
    def test_chunks_columns(self, cur, column):
        assert _column_exists(cur, "chunks", column), \
            f"Колонка 'chunks.{column}' не найдена"

    @pytest.mark.parametrize("column", [
        "id", "channel", "status", "started_at", "closed_at",
    ])
    def test_conversations_columns(self, cur, column):
        assert _column_exists(cur, "conversations", column), \
            f"Колонка 'conversations.{column}' не найдена"

    @pytest.mark.parametrize("column", [
        "id", "conversation_id", "role", "content",
        "retrieved_chunk_ids", "grounding_score", "escalated", "created_at",
    ])
    def test_messages_columns(self, cur, column):
        assert _column_exists(cur, "messages", column), \
            f"Колонка 'messages.{column}' не найдена"


# ---------------------------------------------------------------------------
# Индексы
# ---------------------------------------------------------------------------

class TestIndexes:
    @pytest.mark.parametrize("index", [
        "idx_documents_category",
        "idx_documents_is_active",
        "idx_documents_doc_type",
        "idx_chunks_document_id",
        "idx_chunks_embedding",
        "idx_chunks_content_tsv",
        "idx_conversations_status",
        "idx_messages_conversation_id",
        "idx_messages_escalated",
        "idx_feedback_message_id",
        "idx_eval_dataset_category",
    ])
    def test_index_exists(self, cur, index):
        assert _index_exists(cur, index), f"Индекс '{index}' не найден"


class TestInsertAndSelect:
    def test_insert_document(self, cur):
        cur.execute(
            """
            INSERT INTO documents (title, category, doc_type, updated_at, raw_content)
            VALUES ('Test Doc', 'card_blocking', 'main', '2024-01-01', 'raw')
            RETURNING id
            """
        )
        doc_id = cur.fetchone()[0]
        assert doc_id is not None

    def test_insert_chunk_with_embedding(self, cur):
        cur.execute(
            """
            INSERT INTO documents (title, category, doc_type, updated_at, raw_content)
            VALUES ('Doc', 'transfer', 'main', '2024-01-01', 'raw')
            RETURNING id
            """
        )
        doc_id = cur.fetchone()[0]

        embedding = [0.1] * 384
        cur.execute(
            """
            INSERT INTO chunks (document_id, content, chunk_index, embedding)
            VALUES (%s, 'chunk text', 0, %s::vector)
            RETURNING id
            """,
            (doc_id, embedding),
        )
        chunk_id = cur.fetchone()[0]
        assert chunk_id is not None

    def test_insert_conversation_and_message(self, cur):
        cur.execute(
            "INSERT INTO conversations DEFAULT VALUES RETURNING id"
        )
        conv_id = cur.fetchone()[0]

        cur.execute(
            """
            INSERT INTO messages (conversation_id, role, content)
            VALUES (%s, 'user', 'Привет')
            RETURNING id
            """,
            (conv_id,),
        )
        msg_id = cur.fetchone()[0]
        assert msg_id is not None

    def test_insert_feedback(self, cur):
        cur.execute("INSERT INTO conversations DEFAULT VALUES RETURNING id")
        conv_id = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO messages (conversation_id, role, content) VALUES (%s, 'user', 'Q') RETURNING id",
            (conv_id,),
        )
        msg_id = cur.fetchone()[0]

        cur.execute(
            "INSERT INTO feedback (message_id, rating) VALUES (%s, 1) RETURNING id",
            (msg_id,),
        )
        assert cur.fetchone()[0] is not None

    def test_insert_eval_dataset_entry(self, cur):
        cur.execute(
            """
            INSERT INTO eval_dataset (question, expected_answer)
            VALUES ('Как заблокировать карту?', 'Позвоните на горячую линию')
            RETURNING id
            """
        )
        assert cur.fetchone()[0] is not None

class TestDefaults:
    def test_document_is_active_default_true(self, cur):
        cur.execute(
            """
            INSERT INTO documents (title, category, doc_type, updated_at, raw_content)
            VALUES ('D', 'c', 'main', '2024-01-01', 'r')
            RETURNING is_active
            """
        )
        assert cur.fetchone()[0] is True

    def test_conversation_channel_default(self, cur):
        cur.execute("INSERT INTO conversations DEFAULT VALUES RETURNING channel")
        assert cur.fetchone()[0] == "telegram"

    def test_conversation_status_default(self, cur):
        cur.execute("INSERT INTO conversations DEFAULT VALUES RETURNING status")
        assert cur.fetchone()[0] == "active"

    def test_message_escalated_default_false(self, cur):
        cur.execute("INSERT INTO conversations DEFAULT VALUES RETURNING id")
        conv_id = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO messages (conversation_id, role, content) VALUES (%s, 'user', 'Q') RETURNING escalated",
            (conv_id,),
        )
        assert cur.fetchone()[0] is False



class TestConstraints:
    def test_feedback_rating_invalid_value_raises(self, cur):
        """Рейтинг принимает только -1 или 1."""
        cur.execute("INSERT INTO conversations DEFAULT VALUES RETURNING id")
        conv_id = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO messages (conversation_id, role, content) VALUES (%s, 'user', 'Q') RETURNING id",
            (conv_id,),
        )
        msg_id = cur.fetchone()[0]

        with pytest.raises(Exception, match="feedback_rating_check|violates check"):
            cur.execute(
                "INSERT INTO feedback (message_id, rating) VALUES (%s, 5)", (msg_id,)
            )

    def test_chunk_fk_invalid_document_raises(self, cur):
        """Нельзя вставить чанк с несуществующим document_id."""
        fake_id = "00000000-0000-0000-0000-000000000000"
        with pytest.raises(Exception, match="foreign key|violates foreign"):
            cur.execute(
                "INSERT INTO chunks (document_id, content, chunk_index) VALUES (%s, 'x', 0)",
                (fake_id,),
            )

    def test_message_fk_invalid_conversation_raises(self, cur):
        """Нельзя вставить сообщение с несуществующим conversation_id."""
        fake_id = "00000000-0000-0000-0000-000000000000"
        with pytest.raises(Exception, match="foreign key|violates foreign"):
            cur.execute(
                "INSERT INTO messages (conversation_id, role, content) VALUES (%s, 'user', 'Q')",
                (fake_id,),
            )

    def test_document_title_not_null(self, cur):
        with pytest.raises(Exception, match="null value|not-null"):
            cur.execute(
                "INSERT INTO documents (category, doc_type, updated_at, raw_content) VALUES ('c', 'main', '2024-01-01', 'r')"
            )


class TestCascadeDelete:
    def test_delete_document_cascades_to_chunks(self, cur):
        cur.execute(
            "INSERT INTO documents (title, category, doc_type, updated_at, raw_content) VALUES ('D', 'c', 'main', '2024-01-01', 'r') RETURNING id"
        )
        doc_id = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO chunks (document_id, content, chunk_index) VALUES (%s, 'text', 0) RETURNING id",
            (doc_id,),
        )
        chunk_id = cur.fetchone()[0]

        cur.execute("DELETE FROM documents WHERE id = %s", (doc_id,))

        cur.execute("SELECT id FROM chunks WHERE id = %s", (chunk_id,))
        assert cur.fetchone() is None, "Чанк должен удалиться вместе с документом"

    def test_delete_conversation_cascades_to_messages(self, cur):
        cur.execute("INSERT INTO conversations DEFAULT VALUES RETURNING id")
        conv_id = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO messages (conversation_id, role, content) VALUES (%s, 'user', 'Q') RETURNING id",
            (conv_id,),
        )
        msg_id = cur.fetchone()[0]

        cur.execute("DELETE FROM conversations WHERE id = %s", (conv_id,))

        cur.execute("SELECT id FROM messages WHERE id = %s", (msg_id,))
        assert cur.fetchone() is None, "Сообщение должно удалиться вместе с диалогом"

    def test_delete_message_cascades_to_feedback(self, cur):
        cur.execute("INSERT INTO conversations DEFAULT VALUES RETURNING id")
        conv_id = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO messages (conversation_id, role, content) VALUES (%s, 'user', 'Q') RETURNING id",
            (conv_id,),
        )
        msg_id = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO feedback (message_id, rating) VALUES (%s, 1) RETURNING id",
            (msg_id,),
        )
        fb_id = cur.fetchone()[0]

        cur.execute("DELETE FROM messages WHERE id = %s", (msg_id,))

        cur.execute("SELECT id FROM feedback WHERE id = %s", (fb_id,))
        assert cur.fetchone() is None, "Фидбек должен удалиться вместе с сообщением"


class TestVectorSearch:
    def test_cosine_similarity_search_returns_nearest(self, cur):
        """Вставляем два чанка и проверяем, что косинусный поиск возвращает ближайший."""
        cur.execute(
            "INSERT INTO documents (title, category, doc_type, updated_at, raw_content) VALUES ('D', 'c', 'main', '2024-01-01', 'r') RETURNING id"
        )
        doc_id = cur.fetchone()[0]

        # Первый вектор: единичный по первому измерению
        v1 = [1.0] + [0.0] * 383
        # Второй вектор: единичный по второму измерению (ортогональный к запросу)
        v2 = [0.0, 1.0] + [0.0] * 382
        # Запрос близок к v1
        query = [0.99, 0.01] + [0.0] * 382

        cur.execute(
            "INSERT INTO chunks (document_id, content, chunk_index, embedding) VALUES (%s, 'near', 0, %s::vector) RETURNING id",
            (doc_id, v1),
        )
        near_id = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO chunks (document_id, content, chunk_index, embedding) VALUES (%s, 'far', 1, %s::vector) RETURNING id",
            (doc_id, v2),
        )

        cur.execute(
            """
            SELECT id FROM chunks
            WHERE document_id = %s
            ORDER BY embedding <=> %s::vector
            LIMIT 1
            """,
            (doc_id, query),
        )
        result_id = cur.fetchone()[0]
        assert result_id == near_id, "Косинусный поиск вернул неправильный чанк"



class TestFullTextSearch:
    def test_content_tsv_populated_automatically(self, cur):
        """Генерируемая колонка content_tsv заполняется без явного INSERT."""
        cur.execute(
            "INSERT INTO documents (title, category, doc_type, updated_at, raw_content) VALUES ('D', 'c', 'main', '2024-01-01', 'r') RETURNING id"
        )
        doc_id = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO chunks (document_id, content, chunk_index) VALUES (%s, 'блокировка карты', 0) RETURNING content_tsv",
            (doc_id,),
        )
        tsv = cur.fetchone()[0]
        assert tsv is not None, "content_tsv должна заполняться автоматически"

    def test_fulltext_search_finds_chunk(self, cur):
        """Полнотекстовый запрос находит чанк по ключевому слову."""
        cur.execute(
            "INSERT INTO documents (title, category, doc_type, updated_at, raw_content) VALUES ('D', 'c', 'main', '2024-01-01', 'r') RETURNING id"
        )
        doc_id = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO chunks (document_id, content, chunk_index) VALUES (%s, 'блокировка карты клиента', 0) RETURNING id",
            (doc_id,),
        )
        chunk_id = cur.fetchone()[0]

        cur.execute(
            "SELECT id FROM chunks WHERE content_tsv @@ plainto_tsquery('russian', 'блокировка') AND document_id = %s",
            (doc_id,),
        )
        assert cur.fetchone()[0] == chunk_id
