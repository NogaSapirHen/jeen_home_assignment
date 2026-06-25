"""Shared CLI helpers used by index_documents.py and search.py.

Keeps the two entry-point scripts thin and ensures both report errors the
same way: a clean one-line message to stderr and a non-zero exit code,
never a raw traceback and never a secret.
"""

from __future__ import annotations

import sys
from typing import Callable

from .errors import AppError


def run(main: Callable[[], int]) -> None:
    """Run a CLI `main` function, translating known errors into clean exits.

    `main` returns a process exit code (0 = success). Any AppError is printed
    as a friendly message; unexpected errors are also caught so the user never
    sees a traceback.
    """
    try:
        sys.exit(main())
    except AppError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:  # last-resort guard, still no traceback
        print(f"Unexpected error: {exc}", file=sys.stderr)
        sys.exit(1)
