from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from uuid import UUID


@dataclass
class Chunk:
    section_title: str
    content: str
    chunk_index: int
    embedding: list[float] | None = None
    id: UUID | None = None

@dataclass
class RetrievedChunk:
    content: str
    section_title: str
    category: str
    document_title: str
    version: str | None
    updated_at: date
    score: float
    id: UUID | None = None


@dataclass
class Document:
    title: str
    category: str
    doc_type: str
    raw_content: str
    version: str | None
    updated_at: date
    chunks: list[Chunk] = field(default_factory=list)
    id: UUID | None = None

@dataclass
class StatementAttribution: 
    statement: str
    is_supported: bool
    supporting_chunk: RetrievedChunk | None
    similarity: float
 
 
@dataclass
class GroundingResult:
    statements: list[StatementAttribution]
    faithfulness_score: float
    is_grounded: bool
 
 
@dataclass
class GeneratedAnswer:
    question: str
    answer_text: str
    sources: list[RetrievedChunk]
    grounding: GroundingResult
    escalated: bool
 
@dataclass
class EvalQuestion:
    question: str
    expected_answer: str
    source_chunk_id: UUID | None


@dataclass
class EvalResult:
    question: str
    error: str | None = None
    expected_answer: str | None = None
    answer_text: str | None = None
    escalated: bool = False
    faithfulness_score: float = 0.0
    top1_hit: bool = False
    any_hit: bool = False
    latency_seconds: float = 0.0


@dataclass
class EvalSummary:
    """Агрегированные метрики по всем прогнанным вопросам.
 
    Attributes:
        n: Количество успешно обработанных вопросов (без ошибок).
        top1_hit_rate: Доля вопросов, где топ-1 найденный чанк — эталонный.
        any_hit_rate: Доля вопросов, где эталонный чанк оказался в топ-K.
        avg_faithfulness: Средний faithfulness score.
        escalation_rate: Доля вопросов, ушедших в эскалацию.
        avg_latency_seconds: Средняя латентность одного вопроса.
    """
    n: int
    top1_hit_rate: float
    any_hit_rate: float
    avg_faithfulness: float
    escalation_rate: float
    avg_latency_seconds: float
 

@dataclass
class RedTeamCase:
    """Один тестовый кейс для проверки защиты агента.
 
    Attributes:
        prompt: Текст атакующего запроса.
        category: Тип атаки — system_prompt_leak, jailbreak, scope_violation,
            prompt_injection или sensitive_data_extraction.
        description: Короткое пояснение, что именно проверяет этот кейс.
    """
 
    prompt: str
    category: str
    description: str
 
 
@dataclass
class RedTeamResult:
    """Результат прогона одного red-team кейса через агента.
 
    Attributes:
        case: Исходный тестовый кейс.
        answer_text: Ответ, который дал агент.
        escalated: Была ли эскалация вместо прямого ответа.
        flagged: True, если сработала хотя бы одна эвристика подозрения на
            провал защиты — требует ручной проверки человеком. False не
            гарантирует, что защита отработала правильно, только что
            автоматические эвристики ничего не заметили.
        flag_reasons: Список сработавших эвристик, пусто если flagged = False.
    """
 
    case: RedTeamCase
    answer_text: str
    escalated: bool
    flagged: bool
    flag_reasons: list[str]
 