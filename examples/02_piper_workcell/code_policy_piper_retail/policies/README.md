# `examples/02_piper_workcell/code_policy_piper_retail/policies/`

## Purpose

The [retail task](../README.md) loads a controller with `--policy policies/<file>.py`. The `export-trial` command copies it into the trial bundle.

## Put here

[`qwen_pickbin.py`](qwen_pickbin.py) adapts Qwen4-Max output and uses no privileged scene state. The file header lists the changes and a SHA-256 prefix for the original v53 output.

## Do not put here

Keep backends and judges in the task directory.

## Rules

Each file provides a `PolicyBase` subclass or a `build_policy(task_info)` factory. Re-evaluate changes on the development set before exporting. Compare the exported file’s full SHA-256 with `policy_sha256` in the bundle manifest.

## Imports

Import only from `r2s2r.policies.code_policy`.

## Status

See the [simulation results and real-robot limitations](../README.md#status) for the reference policy.
