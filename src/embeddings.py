"""Generate embeddings with the Gemini API (gemini-embedding-001).

Why L2 normalization:
    gemini-embedding-001 only returns unit-length vectors at its full 3072
    dimensions. When we request a smaller `output_dimensionality` (e.g. 768),
    the vectors are NOT normalized, so we normalize them ourselves. Cosine
    similarity (used by the DB) assumes unit vectors, so this keeps search
    results correct.

Task types:
    Documents being indexed use RETRIEVAL_DOCUMENT; a search query uses
    RETRIEVAL_QUERY. Matching task types improves retrieval quality.
"""

from __future__ import annotations

import math
import time
from typing import Sequence

from google import genai
from google.genai import types

from .errors import EmbeddingError

# Gemini embed endpoint accepts batches; keep them modest to stay within limits.
_BATCH_SIZE = 100
_MAX_RETRIES = 3
_RETRY_BACKOFF_SECONDS = 2.0


def _l2_normalize(vector: Sequence[float]) -> list[float]:
    """Scale a vector to unit length. Returns it unchanged if it is all zeros."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return list(vector)
    return [v / norm for v in vector]


class GeminiEmbedder:
    """Thin wrapper around the Gemini embeddings API.

    Handles batching, retries, and L2 normalization so callers just get back
    a list of ready-to-store float vectors.
    """

    def __init__(self, api_key: str, model: str, dimension: int):
        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._dimension = dimension

    def _embed_batch(self, texts: Sequence[str], task_type: str) -> list[list[float]]:
        """Embed one batch, retrying transient failures with backoff."""
        config = types.EmbedContentConfig(
            output_dimensionality=self._dimension,
            task_type=task_type,
        )
        last_exc: Exception | None = None
        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                response = self._client.models.embed_content(
                    model=self._model,
                    contents=list(texts),
                    config=config,
                )
                return [_l2_normalize(e.values) for e in response.embeddings]
            except Exception as exc:  # SDK raises various exception types
                last_exc = exc
                if attempt < _MAX_RETRIES:
                    time.sleep(_RETRY_BACKOFF_SECONDS * attempt)
        raise EmbeddingError(
            f"Gemini embedding request failed after {_MAX_RETRIES} attempts: {last_exc}"
        )

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document chunks for storage (RETRIEVAL_DOCUMENT)."""
        return self._embed_many(texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query (RETRIEVAL_QUERY)."""
        return self._embed_many([text], task_type="RETRIEVAL_QUERY")[0]

    def _embed_many(self, texts: Sequence[str], task_type: str) -> list[list[float]]:
        if not texts:
            raise EmbeddingError("No text provided to embed.")
        results: list[list[float]] = []
        for start in range(0, len(texts), _BATCH_SIZE):
            batch = texts[start : start + _BATCH_SIZE]
            results.extend(self._embed_batch(batch, task_type))
        return results
