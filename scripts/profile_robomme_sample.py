#!/usr/bin/env python3
"""Break one RoboMME input sample into pickle, history, and transform time."""

from __future__ import annotations

import argparse
import dataclasses
import os
from pathlib import Path
import time

import numpy as np

from mme_vla_suite.models.config.utils import get_history_config
from mme_vla_suite.training import config as training_config
from mme_vla_suite.training.dataset import RoboMMEDataset
from mme_vla_suite.training.dataset import SampleDataset
from openpi.training.data_loader import transform_dataset


def _parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, default=repo_root / "data" / "robomme_preprocessed_data")
    parser.add_argument("--assets-base-dir", type=Path, default=repo_root / "runs" / "assets")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _measure(name: str, fn, indices: list[int], warmup: int) -> None:
    for index in indices[:warmup]:
        fn(index)
    values = []
    for index in indices:
        started = time.perf_counter()
        fn(index)
        values.append(time.perf_counter() - started)
    array = np.asarray(values)
    print(
        f"{name:20s} mean_ms={array.mean() * 1000:.3f} p50_ms={np.percentile(array, 50) * 1000:.3f} "
        f"p90_ms={np.percentile(array, 90) * 1000:.3f} max_ms={array.max() * 1000:.3f}"
    )


def main() -> None:
    args = _parse_args()
    dataset_path = args.dataset_path.resolve()
    base = training_config.get_config("mme_vla_suite")
    model = dataclasses.replace(base.model, use_history=True, history_config="perceptual-framesamp-modul.yaml")
    config = dataclasses.replace(
        base,
        model=model,
        assets_base_dir=str(args.assets_base_dir.resolve()),
        dataset_path=str(dataset_path),
    )
    data_config = config.data.create(config.assets_dirs, config.model)
    history_config = get_history_config(config.model.history_config)
    sample_dataset = SampleDataset(str(dataset_path))
    rng = np.random.default_rng(args.seed)
    indices = rng.choice(len(sample_dataset), size=args.samples, replace=False).tolist()

    _measure("sample_pickle", sample_dataset.__getitem__, indices, args.warmup)

    if args.cache_dir is None:
        os.environ.pop("ROBOMME_FRAME_SAMPLING_CACHE", None)
    else:
        os.environ["ROBOMME_FRAME_SAMPLING_CACHE"] = str(args.cache_dir.resolve())
    raw_dataset = RoboMMEDataset(
        str(dataset_path),
        data_config,
        history_config,
        action_horizon=config.model.action_horizon,
    )

    def history_only(index: int):
        sample = sample_dataset[index]
        episode_index = int(sample["epis_idx"].item())
        step_index = int(sample["step_idx"].item())
        frame_indices = raw_dataset.mem_buffer.get_frame_sampling_indices(
            step_index,
            history_config.budget,
            history_config.token_per_image,
        )
        return raw_dataset._gather_history_feat(frame_indices, episode_index)

    _measure("history_only", history_only, indices, args.warmup)
    _measure("raw_dataset", raw_dataset.__getitem__, indices, args.warmup)
    transformed = transform_dataset(raw_dataset, data_config)
    _measure("with_transforms", transformed.__getitem__, indices, args.warmup)


if __name__ == "__main__":
    main()
