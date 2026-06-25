"""Custom exceptions for the indexing & retrieval pipeline.

Each error maps to a specific failure the assignment asks us to handle.
The CLIs catch these and print a clean, user-friendly message (no stack
traces, no secrets) and exit with a non-zero status code.
"""


class AppError(Exception):
    """Base class for all application errors."""


class ConfigError(AppError):
    """Raised when required configuration / environment variables are missing."""


class FileNotFoundError_(AppError):
    """Raised when the input file does not exist."""


class UnsupportedFileType(AppError):
    """Raised when the file extension is not a supported document type."""


class NoTextExtracted(AppError):
    """Raised when a document contains no extractable text."""


class EmbeddingError(AppError):
    """Raised when the Gemini embedding API call fails."""


class DatabaseError(AppError):
    """Raised when connecting to or querying PostgreSQL fails."""
