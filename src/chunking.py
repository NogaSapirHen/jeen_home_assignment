"""Split clean text into chunks using interchangeable strategies.

Strategy pattern: every strategy implements `ChunkingStrategy.chunk(text)`
and is registered by name. The CLI's `--strategy` value selects one via
`get_strategy(name)`.

Strategies:
    fixed      - fixed-size character windows with overlap
    sentence   - group whole sentences up to a size budget
    paragraph  - split on blank lines (one paragraph per chunk)
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

# Default sizing (characters). Kept small and explicit for readability;
# could be made configurable later without changing callers.
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_OVERLAP = 200

# Sentence boundary: end punctuation (. ! ?) followed by whitespace.
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


class ChunkingStrategy(ABC):
    """Common interface for all chunking strategies."""

    name: str

    @abstractmethod
    def chunk(self, text: str) -> list[str]:
        """Split `text` into a list of non-empty chunk strings."""
        raise NotImplementedError


class FixedSizeChunking(ChunkingStrategy):
    """Fixed-size character windows that overlap by `overlap` characters.

    Overlap preserves context across chunk boundaries so a sentence split
    mid-window still appears (partially) in both neighbouring chunks.
    """

    name = "fixed"

    def __init__(self, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if not 0 <= overlap < chunk_size:
            raise ValueError("overlap must be >= 0 and smaller than chunk_size.")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str) -> list[str]:
        step = self.chunk_size - self.overlap
        chunks: list[str] = []
        for start in range(0, len(text), step):
            window = text[start : start + self.chunk_size].strip()
            if window:
                chunks.append(window)
        return chunks


class SentenceChunking(ChunkingStrategy):
    """Group whole sentences together until a character budget is reached.

    Keeps sentences intact (never splits mid-sentence) while avoiding tiny
    one-sentence chunks by packing several sentences per chunk.
    """

    name = "sentence"

    def __init__(self, max_chars: int = DEFAULT_CHUNK_SIZE):
        if max_chars <= 0:
            raise ValueError("max_chars must be positive.")
        self.max_chars = max_chars

    def chunk(self, text: str) -> list[str]:
        sentences = [s.strip() for s in _SENTENCE_RE.split(text) if s.strip()]
        chunks: list[str] = []
        current: list[str] = []
        current_len = 0

        for sentence in sentences:
            # +1 accounts for the space joining sentences.
            if current and current_len + len(sentence) + 1 > self.max_chars:
                chunks.append(" ".join(current))
                current = []
                current_len = 0
            current.append(sentence)
            current_len += len(sentence) + 1

        if current:
            chunks.append(" ".join(current))
        return chunks


class ParagraphChunking(ChunkingStrategy):
    """One chunk per paragraph (paragraphs separated by blank lines)."""

    name = "paragraph"

    def chunk(self, text: str) -> list[str]:
        paragraphs = re.split(r"\n\s*\n", text)
        return [p.strip() for p in paragraphs if p.strip()]


# Registry: strategy name -> factory producing a configured instance.
_STRATEGIES: dict[str, ChunkingStrategy] = {
    s.name: s
    for s in (FixedSizeChunking(), SentenceChunking(), ParagraphChunking())
}


def available_strategies() -> list[str]:
    """Return the list of valid strategy names (for CLI choices)."""
    return sorted(_STRATEGIES.keys())


def get_strategy(name: str) -> ChunkingStrategy:
    """Look up a chunking strategy by name.

    Raises:
        ValueError: if the name is not a registered strategy.
    """
    strategy = _STRATEGIES.get(name)
    if strategy is None:
        raise ValueError(
            f"Unknown strategy '{name}'. Choose one of: {', '.join(available_strategies())}."
        )
    return strategy
