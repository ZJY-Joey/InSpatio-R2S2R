# `tests/unit/tasks/ur10e_insertion/`

## Purpose

Test the standalone insertion workflow on CPU without station assets.

## Put here

Synthetic tests of placement, camera projection, binary motion, seating, input integrity and export metadata.

## Do not put here

Hardware logs, station calibration, simulation output or tests that launch Kit.

## Rules

Use temporary directories and the `fast` marker. Run `python -m pytest tests/unit/tasks/ur10e_insertion` from the repository root.

## Imports

Import the [task modules](../../../../src/r2s2r/tasks/ur10e_insertion/README.md) without starting a simulator.

## Status

These tests check the software contracts. Use the pilot workflow for contact and video checks.
