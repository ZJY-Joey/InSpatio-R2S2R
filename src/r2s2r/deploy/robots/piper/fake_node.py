#!/usr/bin/env python3
# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Fake agilex_piper hardware node — thin wrapper over src/r2s2r/deploy/robots/fake_common.py."""

from __future__ import annotations

from r2s2r.deploy.robots.fake_common import main

if __name__ == "__main__":
    main("agilex_piper")
