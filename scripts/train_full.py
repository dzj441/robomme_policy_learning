#!/usr/bin/env python3
"""Run one real training pass, skipping ``train.py``'s tentative pass."""

import train as _train
import mme_vla_suite.training.config as _config


if __name__ == "__main__":
    _train.main(_config.cli(), tentative_run=False)
