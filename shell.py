#!/usr/bin/env python3
"""agentic-shell launcher.

The implementation lives in the ``agentic_shell`` package; this file only starts it, so
``./shell.py``, ``python shell.py`` and ``run.sh`` / ``run.ps1`` keep working. (Extra command-line
arguments, such as the TARGET that run.sh passes, are accepted and currently ignored.)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agentic_shell.repl import main  # noqa: E402  (after the path fix)

if __name__ == "__main__":
    main(sys.argv[1:])
