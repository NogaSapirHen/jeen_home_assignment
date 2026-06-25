"""PostgreSQL + pgvector storage and semantic search.

Responsibilities:
  - connect to Postgres using POSTGRES_URL
  - ensure the pgvector extension, the chunks table, and an index exist
  - insert chunk rows (text + embedding + metadata)
  - run vector similarity search and return the closest chunks

All database failures are wrapped in `DatabaseError` so the CLIs can print a
clean message instead of a raw psycopg traceback.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Sequence

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector

from .errors import DatabaseError

TABLE_NAME = "document_chunks"

# Fail fast instead of hanging forever if the database host is unreachable.
CONNECT_TIMEOUT_SECONDS = 10


@dataclass
class SearchResult:
    """A single search hit returned to the caller."""

    id: int
    chunk_text: str
    filename: str
    split_strategy: str
    similarity: float  # 1.0 = identical, 0.0 = orthogonal (cosine)


@contextmanager
def connect(postgres_url: str) -> Iterator[psycopg.Connection]:
    """Open a Postgres connection with the pgvector adapter registered.

    Used as a context manager so the connection is always closed.

    Raises:
        DatabaseError: if the connection cannot be established.
    """
    try:
        conn = psycopg.connect(postgres_url, connect_timeout=CONNECT_TIMEOUT_SECONDS)
    except psycopg.Error as exc:
        raise DatabaseError(f"Could not connect to PostgreSQL: {exc}") from exc

    try:
        # The pgvector extension must exist before register_vector() can look up
        # the `vector` type. Creating it here makes connect() self-sufficient,
        # even against a brand-new database.
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.commit()
        register_vector(conn)
        yield conn
    except psycopg.Error as exc:
        raise DatabaseError(f"Failed to initialize pgvector: {exc}") from exc
    finally:
        conn.close()


def ensure_schema(conn: psycopg.Connection, embedding_dim: int) -> None:
    """Create the pgvector extension, chunks table, and similarity index.

    Idempotent: safe to call on every run. The embedding column is fixed to
    `embedding_dim`, so all rows in the table must share the same dimension.

    Raises:
        DatabaseError: if any DDL statement fails.
    """
    try:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
                    id             SERIAL PRIMARY KEY,
                    chunk_text     TEXT        NOT NULL,
                    embedding      vector({embedding_dim}) NOT NULL,
                    filename       TEXT        NOT NULL,
                    split_strategy TEXT        NOT NULL,
                    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
                );
                """
            )
            # HNSW cosine index for fast approximate search (dims <= 2000).
            cur.execute(
                f"""
                CREATE INDEX IF NOT EXISTS {TABLE_NAME}_embedding_idx
                ON {TABLE_NAME}
                USING hnsw (embedding vector_cosine_ops);
                """
            )
        conn.commit()
    except psycopg.Error as exc:
        conn.rollback()
        raise DatabaseError(f"Failed to set up database schema: {exc}") from exc


def insert_chunks(
    conn: psycopg.Connection,
    *,
    chunks: Sequence[str],
    embeddings: Sequence[Sequence[float]],
    filename: str,
    split_strategy: str,
) -> int:
    """Insert chunk rows. Returns the number of rows inserted.

    `chunks` and `embeddings` must be the same length and aligned by index.

    Raises:
        DatabaseError: if the insert fails.
    """
    if len(chunks) != len(embeddings):
        raise DatabaseError("chunks and embeddings length mismatch.")

    rows = [
        (text, Vector(list(embedding)), filename, split_strategy)
        for text, embedding in zip(chunks, embeddings)
    ]
    try:
        with conn.cursor() as cur:
            cur.executemany(
                f"""
                INSERT INTO {TABLE_NAME}
                    (chunk_text, embedding, filename, split_strategy)
                VALUES (%s, %s, %s, %s);
                """,
                rows,
            )
        conn.commit()
        return len(rows)
    except psycopg.Error as exc:
        conn.rollback()
        raise DatabaseError(f"Failed to insert chunks: {exc}") from exc


def search(
    conn: psycopg.Connection,
    *,
    query_embedding: Sequence[float],
    limit: int = 5,
    split_strategy: str | None = None,
) -> list[SearchResult]:
    """Return the `limit` most similar chunks to `query_embedding`.

    Uses cosine distance (`<=>`); similarity is reported as `1 - distance`.
    Optionally filter to a single `split_strategy`.

    Raises:
        DatabaseError: if the query fails.
    """
    # Build the SQL and parameter list together so placeholders stay aligned
    # with their values, in the exact left-to-right order they appear.
    # Wrap as a pgvector Vector so psycopg sends it as `vector`, not float8[].
    vec = Vector(list(query_embedding))
    where_clause = ""
    params: list = [vec]  # 1) similarity: 1 - (embedding <=> %s)
    if split_strategy:
        where_clause = "WHERE split_strategy = %s"
        params.append(split_strategy)  # 2) filter
    params.append(vec)  # 3) ORDER BY embedding <=> %s
    params.append(limit)  # 4) LIMIT %s

    try:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT id, chunk_text, filename, split_strategy,
                       1 - (embedding <=> %s) AS similarity
                FROM {TABLE_NAME}
                {where_clause}
                ORDER BY embedding <=> %s
                LIMIT %s;
                """,
                params,
            )
            rows = cur.fetchall()
    except psycopg.Error as exc:
        raise DatabaseError(f"Search query failed: {exc}") from exc

    return [
        SearchResult(
            id=row[0],
            chunk_text=row[1],
            filename=row[2],
            split_strategy=row[3],
            similarity=float(row[4]),
        )
        for row in rows
    ]
