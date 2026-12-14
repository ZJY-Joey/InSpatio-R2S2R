# `examples/01_desktop_quickstart/code_policy_6dof/policies/`

## Purpose

The [6-DOF example](../README.md) loads a controller with `--policy policies/<file>.py`.

## Put here

[`articulated_classical.py`](articulated_classical.py) uses the robot-only model for kinematics.

## Do not put here

Keep simulation backends and judges in the task directory.

## Rules

Each file provides a `PolicyBase` subclass or a `build_policy(task_info)` factory. Use no privileged scene state.

## Imports

Import only from `r2s2r.policies.code_policy`.

## Status

V1.0 includes one reference policy.
