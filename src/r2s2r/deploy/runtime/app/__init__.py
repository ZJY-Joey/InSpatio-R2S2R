# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Application engine — command handlers and runtime/session state. The main loop
and run() entry point live in r2s2r.deploy.station.run.

Modules:
    handlers  action handlers (policy connect, publish, setup/reset/run)
    state     SessionState / RuntimeState dataclasses and helpers
    console   stdlib HTTP console server (browser → command_queue)
"""
