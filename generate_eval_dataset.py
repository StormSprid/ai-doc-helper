"""Генерирует черновик eval-датасета: QA-пары из чанков базы знаний через LLM.

Проходит по всем чанкам в БД, для каждого просит Gemini составить 1-2
вопроса с эталонными ответами, и сохраняет их в таблицу eval_dataset с
is_validated = false — то есть каждая строка требует ручной проверки
перед использованием как golden set.

Это одноразовый dev-инструмент, не часть production RAG-пайплайна.

Usage:
    poetry run python generate_eval_dataset.py

Environment variables:
    DATABASE_URL, GEMINI_API_KEY, GEMINI_BASE_URL, GEMINI_MODEL
"""

from __future__ import annotations

import json
import os
import sys
import time

import psycopg
import requests
from dotenv import load_dotenv

load_dotenv()

_DEFAULT_DATABASE_URL = "postgresql://rag_admin:rag_password@localhost:5432/smartbank_rag"
_DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_DEFAULT_GEMINI_MODEL = "gemini-flash-latest"
_QUESTIONS_PER_CHUNK = 2
_SLEEP_BETWEEN_REQUESTS_SECONDS = 25
_MAX_RETRIES = 4
_RETRY_BASE_DELAY_SECONDS = 3  # 3s, 6s, 12s, 24s — на случай временной 503-перегрузки
_RETRY_DELAY_SECONDS_429 = 60
_GENERATION_PROMPT_TEMPLATE = """Вот фрагмент документа из базы знаний банка SmartBank:
 
{chunk_content}
 
Составь {n} вопрос(а), на которые этот текст даёт чёткий, конкретный ответ.
Для каждого вопроса дай эталонный ответ, основанный ТОЛЬКО на этом тексте.
Вопросы должны звучать так, как их мог бы задать реальный клиент банка.
 
НЕ составляй вопросы вида:
- "Что регламентирует этот документ?"
- "Для каких клиентов предназначена эта инструкция?"
- "Кто из сотрудников обязан это соблюдать?"
- любые другие вопросы ПРО САМ ДОКУМЕНТ, а не про факт для клиента
- "Есть ли у SmartBank программа X?" / "Действует ли правило Y?"
- "Могу ли я получить информацию о X?" / "Предоставляет ли банк X?"
- любые да/нет-вопросы или вопросы-подтверждения существования чего-либо,
  на которые можно ответить одним словом "да" без конкретики
 
Вопрос ОБЯЗАТЕЛЬНО должен содержать сам предмет спроса как конкретную
величину — сумму в тенге, срок в днях/месяцах, процент, лимит, номер
телефона и т.п. Формулируй вопрос так, будто клиент уже знает, что услуга
существует, и спрашивает про её конкретные условия. Например, не
"есть ли комиссия за перевод", а "какая комиссия за перевод на карту
другого банка".
 
Если в тексте нет ни одной такой конкретной величины (например, это
вводный абзац о назначении документа без цифр и условий) — верни пустой
список [].
 
Эталонный ответ должен содержать ту же конкретную величину, что и вопрос —
не пересказывай текст общими словами, приведи точное число/срок/условие.
 
Верни ответ СТРОГО в формате JSON, без markdown-разметки и без пояснений:
[
  {{"question": "...", "expected_answer": "..."}}
]
"""


def generate_qa_pairs(
    chunk_content: str, api_key: str, base_url: str, model: str
) -> list[dict]:
    """Генерирует QA-пары для одного чанка через Gemini.

    Ретраит с экспоненциальной задержкой при 503 (сервер временно
    перегружен) — это частая, но проходящая ошибка на бесплатном тире.

    Args:
        chunk_content: Текст чанка.
        api_key: Ключ Gemini API.
        base_url: Базовый URL Gemini API.
        model: Имя модели.

    Returns:
        Список словарей {"question": ..., "expected_answer": ...}.

    Raises:
        requests.HTTPError: Если после всех попыток Gemini API всё ещё
            возвращает ошибку.
        requests.RequestException: Если после всех попыток так и не
            удалось получить ответ (таймаут, обрыв соединения).
        json.JSONDecodeError: Если ответ модели не удалось распарсить как JSON.
    """
    prompt = _GENERATION_PROMPT_TEMPLATE.format(
        chunk_content=chunk_content, n=_QUESTIONS_PER_CHUNK
    )

    last_error: requests.RequestException | None = None

    for attempt in range(_MAX_RETRIES):
        try:
            response = requests.post(
                f"{base_url}/models/{model}:generateContent",
                headers={"Content-Type": "application/json", "X-goog-api-key": api_key},
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=60,
            )
        except (requests.Timeout, requests.ConnectionError) as error:
            last_error = error
            delay = _RETRY_BASE_DELAY_SECONDS * (2**attempt)
            print(f"    network error ({error.__class__.__name__}), retrying in {delay}s...")
            time.sleep(delay)
            continue

        if response.status_code == 429:
            last_error = requests.HTTPError(
                f"429 Too Many Requests (attempt {attempt + 1}/{_MAX_RETRIES})"
            )
            delay = _RETRY_DELAY_SECONDS_429 * (2**attempt)
            print(f"    429 body: {response.text}")
            print(f"    429, retrying in {delay}s...")
            time.sleep(delay)
            continue

        if response.status_code == 503:
            last_error = requests.HTTPError(
                f"503 Service Unavailable (attempt {attempt + 1}/{_MAX_RETRIES})"
            )
            delay = _RETRY_BASE_DELAY_SECONDS * (2**attempt)
            print(f"    503, retrying in {delay}s...")
            time.sleep(delay)
            continue

        response.raise_for_status()
        raw_text = response.json()["candidates"][0]["content"]["parts"][0]["text"]

        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("```")[1]
            cleaned = cleaned.removeprefix("json").strip()

        return json.loads(cleaned)

    raise last_error


def main() -> None:
    """Проходит по всем чанкам БД и генерирует для них черновик eval-датасета."""
    database_url = os.environ.get("DATABASE_URL", _DEFAULT_DATABASE_URL)
    gemini_api_key = os.environ.get("GEMINI_API_KEY")
    gemini_base_url = os.environ.get("GEMINI_BASE_URL", _DEFAULT_GEMINI_BASE_URL)
    gemini_model = os.environ.get("GEMINI_MODEL", _DEFAULT_GEMINI_MODEL)

    if not gemini_api_key:
        print("GEMINI_API_KEY environment variable is not set.")
        sys.exit(1)

    connection = psycopg.connect(database_url)
    cursor = connection.cursor()

    cursor.execute("SELECT id, content FROM chunks ORDER BY chunk_index")
    all_chunks = cursor.fetchall()

    cursor.execute("SELECT DISTINCT source_chunk_id FROM eval_dataset WHERE source_chunk_id IS NOT NULL")
    already_processed = {row[0] for row in cursor.fetchall()}

    chunks = [(chunk_id, content) for chunk_id, content in all_chunks if chunk_id not in already_processed]

    print(f"Found {len(all_chunks)} chunks total, {len(already_processed)} already processed.")
    print(f"Generating QA pairs for the remaining {len(chunks)}...\n")

    total_generated = 0
    total_skipped = 0

    for chunk_id, content in chunks:
        try:
            qa_pairs = generate_qa_pairs(
                content, gemini_api_key, gemini_base_url, gemini_model
            )
        except (requests.RequestException, json.JSONDecodeError, KeyError, IndexError) as error:
            print(f"  [SKIP] chunk {chunk_id}: {error}")
            total_skipped += 1
            time.sleep(_SLEEP_BETWEEN_REQUESTS_SECONDS)
            continue

        for pair in qa_pairs:
            cursor.execute(
                """
                INSERT INTO eval_dataset
                    (question, expected_answer, source_chunk_id, category, is_validated)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (pair["question"], pair["expected_answer"], chunk_id, "normal", False),
            )
            total_generated += 1

        connection.commit()
        print(f"  chunk {chunk_id}: +{len(qa_pairs)} questions")
        time.sleep(_SLEEP_BETWEEN_REQUESTS_SECONDS)

    cursor.close()
    connection.close()

    print(f"\nDone. Generated: {total_generated}. Skipped: {total_skipped}.")
    print("All rows have is_validated = false — review manually before using as golden set.")


if __name__ == "__main__":
    main()