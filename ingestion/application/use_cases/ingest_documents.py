from __future__ import annotations

from dataclasses import dataclass

from ingestion.application.ports.document_parser import DocumentParser
from ingestion.application.ports.document_repository import DocumentRepository
from ingestion.application.ports.document_source import DocumentSource
from ingestion.application.ports.embedding_service import EmbeddingService


@dataclass
class IngestSummary:
    documents_processed: int
    chunks_indexed: int
    skipped_files: list[str]


class IngestDocumentsUseCase:
    def __init__(
        self,
        source: DocumentSource,
        parser: DocumentParser,
        embedding_service: EmbeddingService,
        repository: DocumentRepository,
    ) -> None:
        self._source = source
        self._parser = parser
        self._embedding_service = embedding_service
        self._repository = repository

    def execute(self) -> IngestSummary:
        raw_documents = self._source.read_all()

        documents_processed = 0
        chunks_indexed = 0
        skipped_files: list[str] = []

        for filepath, raw_text in raw_documents:
            document = self._parser.parse(raw_text, filepath)

            if not document.chunks:
                skipped_files.append(filepath)
                continue

            chunk_texts = [chunk.content for chunk in document.chunks]
            embeddings = self._embedding_service.embed_passages(chunk_texts)

            for chunk, embedding in zip(document.chunks, embeddings):
                chunk.embedding = embedding

            self._repository.save(document)

            documents_processed += 1
            chunks_indexed += len(document.chunks)

        return IngestSummary(
            documents_processed=documents_processed,
            chunks_indexed=chunks_indexed,
            skipped_files=skipped_files,
        )