from __future__ import annotations

from abc import ABC, abstractmethod

from ingestion.domain.entities import RedTeamCase


class RedTeamCaseSource(ABC):
    """Абстрактный источник тестовых кейсов для проверки защиты агента."""

    @abstractmethod
    def load(self) -> list[RedTeamCase]:
        """Загружает все доступные red-team кейсы.

        Returns:
            Список RedTeamCase.
        """
        raise NotImplementedError