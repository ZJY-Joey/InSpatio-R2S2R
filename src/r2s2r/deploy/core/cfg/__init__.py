# Copyright (c) OpenMMLab. All rights reserved.
# Licensed under the Apache License, Version 2.0 (see src/r2s2r/deploy/LICENSE-APACHE-2.0).
# Modified by InSpatio (2026): pruned and adapted for r2s2r.deploy.core.cfg.

"""Vendored mmengine-style Config + Registry, pruned for the InSpatio-R2S2R robot
inference client (no model build, dataset, distributed, or checkpoint loading).

Source: the config and registry modules of MMEngine (https://github.com/open-mmlab/mmengine).
"""

from .config import Config, ConfigDict, read_base
from .registry import Registry, build_from_cfg

__all__ = [
    "Config",
    "ConfigDict",
    "Registry",
    "build_from_cfg",
    "read_base",
]
