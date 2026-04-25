"""Per-document logging – Todo #6.

Each document processed by the pipeline gets its own ``pipeline.log``
inside ``<output_dir>/<doc_stem>/pipeline.log``.  This module sets up
and tears down a per-document file handler so that every stage's log
output is captured in one place for post-mortem debugging.

Usage::

    with doc_logging(doc_dir) as doc_logger:
        doc_logger.info("Starting Step 0 …")
        ...
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

_FMT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"


@contextmanager
def doc_logging(
    doc_dir: Path,
    *,
    log_name: str = "pipeline.log",
    level: int = logging.DEBUG,
) -> Generator[logging.Logger, None, None]:
    """Context manager that attaches a file handler for one document.

    Parameters
    ----------
    doc_dir : Path
        The per-document output directory (created if needed).
    log_name : str
        Filename for the log inside *doc_dir*.
    level : int
        Logging level for the file handler (default DEBUG to capture
        everything).

    Yields
    ------
    logging.Logger
        A logger named ``pipeline.<doc_stem>`` that writes to both the
        root logger's handlers *and* the per-document file.
    """
    doc_dir.mkdir(parents=True, exist_ok=True)
    log_path = doc_dir / log_name

    # Create a logger scoped to this document
    doc_stem = doc_dir.name
    logger = logging.getLogger(f"pipeline.{doc_stem}")
    logger.setLevel(level)

    # File handler for this document
    fh = logging.FileHandler(log_path, encoding="utf-8", mode="a")
    fh.setLevel(level)
    fh.setFormatter(logging.Formatter(_FMT, datefmt=_DATEFMT))
    logger.addHandler(fh)

    try:
        logger.info("=== Document processing started: %s ===", doc_stem)
        yield logger
        logger.info("=== Document processing finished: %s ===", doc_stem)
    except Exception:
        logger.exception("=== Document processing FAILED: %s ===", doc_stem)
        raise
    finally:
        fh.close()
        logger.removeHandler(fh)
