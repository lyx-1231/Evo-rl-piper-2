#!/usr/bin/env python3
"""Non-invasive wrapper around `lerobot-value-train` for `--resume=true`.

`lerobot_value_train.py` unconditionally passes `postprocessor_overrides={'unnormalizer_processor': ...}`
when `cfg.value.pretrained_path` is set, whereas `pistar06`'s saved `policy_postprocessor.json` only
contains `device_processor` (no action unnormalizer). This wrapper drops `postprocessor_overrides`
in memory for `Pistar06Config` without modifying any files under `src/`.
"""

from __future__ import annotations

import lerobot.scripts.lerobot_value_train as lvt
from lerobot.values.pistar06.configuration_pistar06 import Pistar06Config

_orig_make_pre_post_processors = lvt.make_pre_post_processors


def _patched_make_pre_post_processors(policy_cfg, pretrained_path=None, **kwargs):
    if isinstance(policy_cfg, Pistar06Config):
        kwargs.pop("postprocessor_overrides", None)
    return _orig_make_pre_post_processors(policy_cfg=policy_cfg, pretrained_path=pretrained_path, **kwargs)


lvt.make_pre_post_processors = _patched_make_pre_post_processors


if __name__ == "__main__":
    lvt.main()
