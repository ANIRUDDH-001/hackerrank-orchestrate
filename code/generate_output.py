#!/usr/bin/env python3
"""Compatibility wrapper for generating output through the production CLI.

This script exists for developer convenience only. It does not contain any
benchmark-specific tickets or handcrafted answers; it simply delegates to
`main.py`, which is the canonical submission entrypoint.
"""
from __future__ import annotations

import sys

from main import main


if __name__ == "__main__":
    sys.exit(main())
