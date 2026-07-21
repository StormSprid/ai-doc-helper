"""Реализация RedTeamCaseSource поверх статичного JSON-файла."""

from __future__ import annotations

import json

from ingestion.application.ports.red_team_case_source import RedTeamCaseSource
from ingestion.domain.entities import RedTeamCase


class JsonRedTeamCaseSource(RedTeamCaseSource):
    """Читает red-team кейсы из JSON-файла вида [{prompt, category, description}]."""

    def __init__(self, filepath: str) -> None:
        """Инициализирует источник путём к JSON-файлу.

        Args:
            filepath: Путь к файлу с кейсами.
        """
        self._filepath = filepath

    def load(self) -> list[RedTeamCase]:
        """Загружает и парсит кейсы из файла.

        Returns:
            Список RedTeamCase.
        """
        with open(self._filepath, "r", encoding="utf-8") as f:
            raw_cases = json.load(f)

        return [
            RedTeamCase(
                prompt=raw["prompt"],
                category=raw["category"],
                description=raw["description"],
            )
            for raw in raw_cases
        ]