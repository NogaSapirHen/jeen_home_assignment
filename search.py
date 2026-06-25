"""Semantic search over indexed document chunks.

Pipeline: embed the query -> vector similarity search -> print results.

Example:
    python search.py --query "login issue"
    python search.py --query "login issue" --top-k 3 --strategy paragraph
"""

from __future__ import annotations

import argparse

from src import database
from src.chunking import available_strategies
from src.cli import run
from src.config import load_settings
from src.embeddings import GeminiEmbedder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Semantic search over indexed documents (pgvector).",
    )
    parser.add_argument(
        "--query",
        required=True,
        help="Natural-language search query.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of results to return (default: 5).",
    )
    parser.add_argument(
        "--strategy",
        default=None,
        choices=available_strategies(),
        help="Optional: only search chunks indexed with this strategy.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.top_k <= 0:
        print("--top-k must be a positive integer.")
        return 1

    settings = load_settings()

    # 1) Embed the query (RETRIEVAL_QUERY task type).
    embedder = GeminiEmbedder(
        api_key=settings.gemini_api_key,
        model=settings.embedding_model,
        dimension=settings.embedding_dim,
    )
    query_embedding = embedder.embed_query(args.query)

    # 2) Vector similarity search.
    with database.connect(settings.postgres_url) as conn:
        database.ensure_schema(conn, settings.embedding_dim)
        results = database.search(
            conn,
            query_embedding=query_embedding,
            limit=args.top_k,
            split_strategy=args.strategy,
        )

    # 3) Present results (handle the empty case explicitly).
    _print_results(args.query, results)
    return 0


def _print_results(query: str, results: list[database.SearchResult]) -> None:
    if not results:
        print(f'No results found for: "{query}"')
        return

    print(f'Top {len(results)} result(s) for: "{query}"\n')
    for rank, r in enumerate(results, start=1):
        print(f"#{rank}  similarity={r.similarity:.4f}  "
              f"[{r.filename} | {r.split_strategy} | id={r.id}]")
        print(f"    {_preview(r.chunk_text)}\n")


def _preview(text: str, max_len: int = 300) -> str:
    """Shorten a chunk for readable terminal output."""
    text = " ".join(text.split())  # collapse newlines/whitespace for display
    return text if len(text) <= max_len else text[:max_len].rstrip() + "..."


if __name__ == "__main__":
    run(main)
