CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto; -- для gen_random_uuid()

-- =========================================================
-- Документы базы знаний
-- =========================================================
CREATE TABLE documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    title TEXT NOT NULL,
    category TEXT NOT NULL,               -- например: card_blocking, transfer_limits
    doc_type TEXT NOT NULL,                -- main / faq / exception / archived
    version TEXT,
    updated_at DATE NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT true,
    raw_content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_documents_category ON documents (category);
CREATE INDEX idx_documents_is_active ON documents (is_active);
CREATE INDEX idx_documents_doc_type ON documents (doc_type);

-- =========================================================
-- Чанки документов с эмбеддингами
-- =========================================================
CREATE TABLE chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    section_title TEXT,
    content TEXT NOT NULL,
    chunk_index INT NOT NULL,
    embedding VECTOR(384),                 -- размерность под multilingual-e5-small; поменяй под свою модель
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_chunks_document_id ON chunks (document_id);

-- Индекс для приближённого поиска по векторам (IVFFlat)
-- lists подбирается примерно как sqrt(кол-во строк); для 200-300 чанков достаточно 10-20
CREATE INDEX idx_chunks_embedding ON chunks
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 10);

-- Полнотекстовый индекс для BM25-подобного sparse-поиска (через ts_vector)
ALTER TABLE chunks ADD COLUMN content_tsv TSVECTOR
    GENERATED ALWAYS AS (to_tsvector('russian', content)) STORED;

CREATE INDEX idx_chunks_content_tsv ON chunks USING GIN (content_tsv);

-- =========================================================
-- Диалоги
-- =========================================================
CREATE TABLE conversations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    channel TEXT NOT NULL DEFAULT 'telegram',   -- telegram / web
    status TEXT NOT NULL DEFAULT 'active',       -- active / escalated / closed
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    closed_at TIMESTAMPTZ
);

CREATE INDEX idx_conversations_status ON conversations (status);

-- =========================================================
-- Сообщения внутри диалога
-- =========================================================
CREATE TABLE messages (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL,                    -- user / assistant / operator
    content TEXT NOT NULL,
    retrieved_chunk_ids UUID[],            -- какие чанки использовались при генерации ответа
    grounding_score REAL,                  -- результат grounding check, 0.0-1.0
    escalated BOOLEAN NOT NULL DEFAULT false,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_messages_conversation_id ON messages (conversation_id);
CREATE INDEX idx_messages_escalated ON messages (escalated);

-- =========================================================
-- Обратная связь пользователя по ответам
-- =========================================================
CREATE TABLE feedback (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    message_id UUID NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    rating SMALLINT NOT NULL CHECK (rating IN (-1, 1)),  -- -1 = дизлайк, 1 = лайк
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_feedback_message_id ON feedback (message_id);

-- =========================================================
-- Eval-датасет (QA-пары для регрессионного тестирования)
-- =========================================================
CREATE TABLE eval_dataset (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    question TEXT NOT NULL,
    expected_answer TEXT NOT NULL,
    source_chunk_id UUID REFERENCES chunks(id),
    category TEXT,                          -- normal / out_of_scope / edge_case
    is_validated BOOLEAN NOT NULL DEFAULT false,  -- прошёл ли ручную проверку
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_eval_dataset_category ON eval_dataset (category);