# `stations/`

Reference stations: real workcells with their robots and cameras.

## Purpose

Start with [PiPER setup](piper_dual/setup.md), then follow the [calibration workflow](../skills/r2s2r-station-calibration/SKILL.md#workflow).

## Put here

- One folder per station.

## Do not put here

- Device drivers belong in `src/r2s2r/hardware/` and station adapters in `src/r2s2r/deploy/robots/`.

## Rules

- Robot model files go here only if their license allows redistribution; otherwise register them in `manifests/`.

## Imports

- Not applicable: this directory holds no Python code.

## Status

The V1.0 reference station is [dual-arm PiPER](piper_dual/README.md).
