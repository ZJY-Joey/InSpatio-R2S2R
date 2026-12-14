"""The training process: registers the dual-PiPER data config, then runs StarVLA's trainer.

    accelerate launch ... -m r2s2r.train.starvla.entry --config_yaml CONFIG [key=value ...]

``r2s2r.train.starvla.cli train`` builds this command. Arguments go to
``starVLA.training.train_starvla`` unchanged; StarVLA is imported only when this runs.
"""

from __future__ import annotations

import runpy
import sys

TRAINER = "starVLA.training.train_starvla"


def main(argv: list[str] | None = None) -> None:
    from r2s2r.policies.starvla import data_config

    data_config.register()
    sys.argv = [TRAINER, *(sys.argv[1:] if argv is None else argv)]
    runpy.run_module(TRAINER, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
