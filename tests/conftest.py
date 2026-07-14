from __future__ import annotations

import os

import psycopg
import pytest


DSN = (
    f"host={os.getenv('POSTGRES_HOST', 'localhost')} "
    f"port={os.getenv('POSTGRES_PORT', '5432')} "
    f"dbname={os.getenv('POSTGRES_DB', 'smartbank_rag')} "
    f"user={os.getenv('POSTGRES_USER', 'rag_admin')} "
    f"password={os.getenv('POSTGRES_PASSWORD', 'rag_password')}"
)


@pytest.fixture(scope="session")
def conn():
    with psycopg.connect(DSN) as c:
        yield c


@pytest.fixture
def cur(conn):
    cursor = conn.cursor()
    yield cursor
    conn.rollback()
    cursor.close()
