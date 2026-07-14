# AI-DOC-Agent

RAG-агент для базы знаний SmartBank. Парсит текстовые документы, генерирует эмбеддинги через `multilingual-e5-small` и сохраняет чанки в PostgreSQL + pgvector.

## Требования

- Python 3.12+
- [Poetry](https://python-poetry.org/docs/#installation)
- Docker + Docker Compose

## Установка

```bash
poetry install
```

## Запуск

### 1. База данных

```bash
docker compose -f deploy/docker-compose.yaml up -d
```

Поднимает PostgreSQL 16 с pgvector на порту `5432`. При первом запуске автоматически применяется миграция `deploy/db/init/001_init.sql`.

Проверить, что контейнер здоров:

```bash
docker compose -f deploy/docker-compose.yaml ps
```

### 2. Парсер документов (ingestion)

```bash
poetry run python -m ingestion.main
```

По умолчанию читает `*.txt` из папки `data/` и пишет в локальную БД. Переменные окружения для переопределения:

| Переменная     | По умолчанию                                                  | Описание                     |
|----------------|---------------------------------------------------------------|------------------------------|
| `DATA_DIR`     | `data`                                                        | Папка с исходными документами |
| `DATABASE_URL` | `postgresql://rag_admin:rag_password@localhost:5432/smartbank_rag` | DSN подключения к БД         |

Пример с кастомными значениями:

```bash
DATA_DIR=my_docs DATABASE_URL=postgresql://user:pass@host:5432/db \
  poetry run python -m ingestion.main
```

Ожидаемый вывод:

```
Loading embedding model...
Connecting to DB...

Documents processed: 22
Chunks indexed:      187
```

## Тесты

Тесты интеграционные — требуют запущеную БД (см. шаг 1).

```bash
poetry run pytest tests/test_migration.py -v
```

Что проверяют тесты:

- расширения `vector` и `pgcrypto` установлены
- все таблицы и колонки присутствуют
- все индексы созданы
- базовый CRUD по всем таблицам
- значения по умолчанию (`is_active`, `channel`, `status`, `escalated`)
- ограничения (`CHECK`, `FK`, `NOT NULL`)
- каскадное удаление (`documents → chunks`, `conversations → messages → feedback`)
- косинусный поиск по векторам (`<=>`)
- полнотекстовый поиск через `content_tsv`

## Структура проекта

```
.
├── data/                  # Исходные документы базы знаний
├── deploy/
│   ├── docker-compose.yaml
│   └── db/init/001_init.sql
├── ingestion/
│   ├── domain/            # Сущности (Document, Chunk)
│   ├── application/       # Use cases и порты (интерфейсы)
│   └── infrastructure/    # Реализации: парсер, эмбеддинги, репозиторий
├── tests/
│   ├── conftest.py
│   └── test_migration.py
└── pyproject.toml
```
