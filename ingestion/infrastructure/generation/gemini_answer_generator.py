from __future__ import annotations

import requests

from ingestion.application.ports.answer_generator import AnswerGenerator
from ingestion.domain.entities import RetrievedChunk


class GeminiAnswerGenerator(AnswerGenerator):
    """Генерирует ответ через нативный Gemini generateContent эндпоинт."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str,
        timeout_seconds: int,
        system_prompt: str,
    ) -> None:
        """Инициализирует генератор ключом, настройками Gemini API и промптом.

        Args:
            api_key: Ключ Gemini API.
            model: Имя модели, например gemini-flash-latest.
            base_url: Базовый URL Gemini API (без /models/... части).
            timeout_seconds: Таймаут HTTP-запроса в секундах.
            system_prompt: Системная инструкция, ограничивающая ответ
                предоставленным контекстом. Загружается из файла в
                composition root, а не хардкодится здесь — так его можно
                итеративно править, не трогая код.
        """
        self._api_key = api_key
        self._model = model
        self._base_url = base_url
        self._timeout_seconds = timeout_seconds
        self._system_prompt = system_prompt

    def generate(self, question: str, context_chunks: list[RetrievedChunk]) -> str:
        """Генерирует ответ на вопрос на основе переданных чанков.

        Args:
            question: Вопрос клиента.
            context_chunks: Чанки, найденные retrieval-пайплайном.

        Returns:
            Текст сгенерированного ответа.

        Raises:
            requests.HTTPError: Если Gemini API вернул код ошибки.
        """
        context_text = self._format_context(context_chunks)
        user_prompt = f"Контекст:\n{context_text}\n\nВопрос клиента: {question}"

        response = requests.post(
            f"{self._base_url}/models/{self._model}:generateContent",
            headers={
                "Content-Type": "application/json",
                "X-goog-api-key": self._api_key,
            },
            json={
                "system_instruction": {"parts": [{"text": self._system_prompt}]},
                "contents": [{"parts": [{"text": user_prompt}]}],
            },
            timeout=self._timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]

    def _format_context(self, chunks: list[RetrievedChunk]) -> str:
        """Форматирует чанки в пронумерованный текстовый блок для промпта."""
        parts = [f"[{i}] {chunk.section_title}\n{chunk.content}" for i, chunk in enumerate(chunks, 1)]
        return "\n\n".join(parts)