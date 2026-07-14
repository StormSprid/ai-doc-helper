from __future__ import annotations

import re
from datetime import date, datetime
from pathlib import Path

from ingestion.application.ports.document_parser import DocumentParser
from ingestion.domain.entities import Chunk, Document

"""
Format:
    ## Заголовок документа
    **Метаданные документа:**
    * **Номер версии:** ...
    * **Дата последнего обновления:** ДД.ММ.ГГГГ
    ---
    ### 1. Название секции
    Текст секции.
    ### N. Часто задаваемые вопросы (FAQ)
    * **Вопрос:** ...
    * **Ответ:** ...
"""

_SECTION_PATTERN = re.compile(r"^###\s+(\d+\.\s*.+?)$", re.MULTILINE)
_QA_PATTERN = re.compile(
    r"\*\s*\*\*Вопрос:\*\*\s*(.+?)\n\*\s*\*\*Ответ:\*\*\s*(.+?)(?=\n\n\*|\Z)",
    re.DOTALL,
)
_TITLE_PATTERN = re.compile(r"^##\s+(.+)$", re.MULTILINE)
_VERSION_PATTERN = re.compile(r"\*\*Номер версии:\*\*\s*(.+)")
_DATE_PATTERN = re.compile(r"\*\*Дата последнего обновления:\*\*\s*(\d{2}\.\d{2}\.\d{4})")


class RegexDocumentParser(DocumentParser):
    """Парсит документы SmartBank в Document с чанками без эмбеддингов."""

    def parse(self, raw_text: str, filepath: str) -> Document:
        category = Path(filepath).stem
        title = self._extract_title(raw_text, fallback=category)
        version = self._extract_version(raw_text)
        updated_at = self._extract_date(raw_text)
        doc_type = "faq" if "faq" in category else "main"

        chunks = self._split_into_chunks(raw_text)

        return Document(
            title=title,
            category=category,
            doc_type=doc_type,
            raw_content=raw_text,
            version=version,
            updated_at=updated_at,
            chunks=chunks,
        )

    def _extract_title(self, text: str, fallback: str) -> str:
        match = _TITLE_PATTERN.search(text)
        return match.group(1).strip() if match else fallback

    def _extract_version(self, text: str) -> str | None:
        match = _VERSION_PATTERN.search(text)
        return match.group(1).strip() if match else None

    def _extract_date(self, text: str) -> date:
        match = _DATE_PATTERN.search(text)
        if not match:
            return datetime.now().date()
        return datetime.strptime(match.group(1), "%d.%m.%Y").date()

    def _split_into_chunks(self, text: str) -> list[Chunk]:
        """Разбивает текст на чанки по ###-секциям.

        FAQ-секции разбиваются дополнительно — по одному чанку на пару
        вопрос-ответ, чтобы retrieval мог найти конкретный вопрос, а не
        всю FAQ-секцию целиком.
        """
        chunks: list[Chunk] = []
        matches = list(_SECTION_PATTERN.finditer(text))
        chunk_index = 0

        for i, match in enumerate(matches):
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            section_title = match.group(1).strip()
            section_content = text[start:end].strip()

            if not section_content:
                continue

            is_faq_section = (
                "вопрос" in section_title.lower() or "faq" in section_title.lower()
            )

            if is_faq_section:
                qa_matches = list(_QA_PATTERN.finditer(section_content))
                if qa_matches:
                    for qa in qa_matches:
                        question = qa.group(1).strip()
                        answer = qa.group(2).strip()
                        chunks.append(
                            Chunk(
                                section_title=f"{section_title} — {question}",
                                content=f"Вопрос: {question}\nОтвет: {answer}",
                                chunk_index=chunk_index,
                            )
                        )
                        chunk_index += 1
                    continue

            chunks.append(
                Chunk(
                    section_title=section_title,
                    content=section_content,
                    chunk_index=chunk_index,
                )
            )
            chunk_index += 1

        return chunks