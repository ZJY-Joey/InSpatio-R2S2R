# `src/r2s2r/code_policy/transports/`

Hardware transports for code policies.

- **Module:** ③′ Code-as-Policy (Sim2Real), layer 4

## Purpose

A transport implements `HardwareTransport` (`r2s2r.policies.code_policy.interfaces`): it reads observations from a robot and sends it the actions of a frozen policy. `real_worker.py` loads one by `file.py:Class` or `package.module:Class`.

## Put here

- `http_100hz.py`: generic HTTP bridge and transport with 100 Hz trajectory chunks; a new robot fills in four driver callbacks.
- `piper.py`: transport for the AgileX PiPER dual-arm station; talks to `src/r2s2r/deploy/robots/piper/code_policy_bridge.py`.

## Do not put here

- Host names, IP addresses and camera serials: they go in a site config outside git (see `../assets/piper/config.example.yaml`).

## Rules

- A bridge is read-only unless it was started with `--allow-command`.
- Policy-writing agents reuse these files and do not edit them.

## Imports

- May import: `r2s2r.policies.code_policy`.
- Dependencies: numpy; OpenCV or Pillow to decode camera frames.

## Status

V1.0: brought over from the InSpatio sim2real policy station (v0.2.0). `piper.py` was verified on the PiPER station before the move; it has not been re-run on hardware since.
