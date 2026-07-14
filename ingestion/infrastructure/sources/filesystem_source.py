
from __future__ import annotations

import glob
import os

from ingestion.application.ports.document_source import DocumentSource


class FileSystemDocumentSource(DocumentSource):
    def __init__(self, data_dir: str) -> None:
        self._data_dir = data_dir

    def read_all(self) -> list[tuple[str, str]]:
        filepaths = sorted(glob.glob(os.path.join(self._data_dir, "*.txt")))

        documents: list[tuple[str, str]] = []
        for filepath in filepaths:
            with open(filepath, "r", encoding="utf-8") as file:
                documents.append((filepath, file.read()))

        return documents