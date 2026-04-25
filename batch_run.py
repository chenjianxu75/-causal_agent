"""Batch runner entrypoint — convenience wrapper around the CLI.

Usage::

    python batch_run.py                          # all docs, default dirs
    python batch_run.py --file "SomeDoc.md"      # single document
    python batch_run.py --resume                 # resume with hash cache
    python batch_run.py -v                       # verbose logging

All arguments are forwarded to ``src.cli.main()``.
"""

import sys

from src.cli import main

if __name__ == "__main__":
    sys.exit(main())
