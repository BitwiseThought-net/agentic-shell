"""Shared pytest markers."""
import os

import pytest

# Tests that run real POSIX programs (echo/ls/cat/bash/...) or POSIX-only OS features
# (os.symlink without privileges, chmod bits). They run on Linux/macOS and are skipped on Windows,
# where the same behaviour is covered by the simulated-Windows tests in test_platform_support.py.
requires_posix = pytest.mark.skipif(
    os.name == "nt",
    reason="runs real POSIX programs (echo/ls/cat/...) or POSIX-only OS features",
)
