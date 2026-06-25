"""Index a document into PostgreSQL/pgvector.

Pipeline: extract text -> chunk -> embed -> store.

Example:
    python index_documents.py --file ./docs/example.pdf --strategy paragraph
"""

from __future__ import annotations

import argparse
import os

from src import database
from src.chunking import available_strategies, get_strategy
from src.cli import run
from src.config import load_settings
from src.embeddings import GeminiEmbedder
from src.extraction import extract_text, supported_extensions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Index a PDF/DOCX file into PostgreSQL with pgvector.",
    )
    parser.add_argument(
        "--file",
        required=True,
        help=f"Path to the document to index ({', '.join(supported_extensions())}).",
    )
    parser.add_argument(
        "--strategy",
        default="paragraph",
        choices=available_strategies(),
        help="Chunking strategy (default: paragraph).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = load_settings()

    # 1) Extract clean text (raises on missing/unsupported/empty file).
    print(f"Extracting text from: {args.file}")
    text = extract_text(args.file)

    # 2) Split into chunks using the chosen strategy.
    strategy = get_strategy(args.strategy)
    chunks = strategy.chunk(text)
    print(f"Created {len(chunks)} chunk(s) using the '{args.strategy}' strategy.")
    if not chunks:
        print("No chunks were produced; nothing to index.")
        return 0

    # 3) Embed all chunks (batched, with retries).
    print(
        f"Generating embeddings with {settings.embedding_model} "
        f"({settings.embedding_dim} dims)..."
    )
    embedder = GeminiEmbedder(
        api_key=settings.gemini_api_key,
        model=settings.embedding_model,
        dimension=settings.embedding_dim,
    )
    embeddings = embedder.embed_documents(chunks)

    # 4) Store chunks + embeddings in Postgres.
    filename = os.path.basename(args.file)  # store the name, not the full path
    with database.connect(settings.postgres_url) as conn:
        database.ensure_schema(conn, settings.embedding_dim)
        inserted = database.insert_chunks(
            conn,
            chunks=chunks,
            embeddings=embeddings,
            filename=filename,
            split_strategy=args.strategy,
        )

    print(f"Done. Indexed {inserted} chunk(s) from '{filename}'.")
    return 0


if __name__ == "__main__":
    run(main)
