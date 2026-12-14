# `src/r2s2r/serve/`

GPU-side policy service.

- **Module:** ④ Serve, layer 4

## Purpose

Loads policy packages through `r2s2r.policies` and answers handshake, reset, infer and stop.

## Put here

- Service implementation and session management.
- [`starvla.py`](starvla.py): serve an exported StarVLA package over WebSocket.

## Do not put here

- Safety logic: protection lives on the station (`r2s2r.deploy.runtime`) and must not depend on the server.

## Rules

- Transport: WebSocket + msgpack, the same as StarVLA's deployment server. Never pickle.
- Expose the service only on trusted networks.
- Keep state per session and clear it on reset, so stateful policies work.

## Imports

- May import: Layers 1–3: `r2s2r.contracts`, `r2s2r.datasets`, `r2s2r.simulators`, `r2s2r.policies`.
- Must not import: Other layer-4 modules (`r2s2r.real2sim`, `r2s2r.collect`, `r2s2r.train`, `r2s2r.deploy`) and layer 5.

## Status

V1.0 supports `r2s2r serve starvla PACKAGE_DIR`. The built-in recipe uses 20 Hz and 30 steps in eager mode. The server reports `control_hz` in its handshake. The station checks the rate if both the server and the model configuration specify one.

The handshake also supplies two SHA-256 digests for evaluation. The server verifies and reuses the weights digest from the package card when present. For a card without a digest it computes `weights_sha256` once at startup. That identifies the file for subsequent comparisons but cannot establish its provenance. The server leaves the package unchanged.

`inference_sha256` covers the model configuration, normalization statistics, local tokenizer when available, caller-supplied overrides, image and state settings, precision and CUDA Graph mode. The handshake transmits the digest without paths or override values. The startup `seed` is reported separately.
