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
 