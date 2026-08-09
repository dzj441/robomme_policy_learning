#!/usr/bin/env python3
"""Measure the real RoboMME input pipeline without running a train step.

This deliberately constructs the same dataset, transforms, collation, shuffle,
and multiprocessing workers used by ``scripts/train.py``.  Timing the PyTorch
loader directly stops immediately before JAX device placement, which separates
host input throughput from model/FSDP throughput.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
from pathlib import Path
import statistics
import time

import jax
import numpy as np

import mme_vla_suite.training.config as training_config
import mme_vla_suite.training.dataloader as training_dataloader


def _parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=repo_root / "data" / "robomme_preprocessed_data",
    )
    parser.add_argument("--assets-base-dir", type=Path, default=repo_root / "runs" / "assets")
    parser.add_argument("--history-config", default="perceptual-framesamp-modul.yaml")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--warmup-batches", type=int, default=4)
    parser.add_argument("--measure-batches", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--jax-placement",
        action="store_true",
        help="Also restore shared tensors and place the batch with the configured JAX sharding.",
    )
    return parser.parse_args()


def _tree_nbytes(tree: object) -> int:
    total = 0
    for leaf in jax.tree_util.tree_leaves(tree):
        if leaf is None or isinstance(leaf, str):
            continue
        array = np.asarray(leaf)
        total += array.nbytes
    return total


def _percentile(values: list[float], percentile: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))


def main() -> None:
    args = _parse_args()
    if args.batch_size <= 0 or args.num_workers < 0:
        raise ValueError("batch size must be positive and worker count must be non-negative")
    if args.warmup_batches < 0 or args.measure_batches <= 0:
        raise ValueError("warmup batches must be non-negative and measured batches must be positive")

    base = training_config.get_config("mme_vla_suite")
    model = dataclasses.replace(
        base.model,
        use_history=True,
        history_config=args.history_config,
    )
    config = dataclasses.replace(
        base,
        model=model,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        dataset_path=str(args.dataset_path.resolve()),
        assets_base_dir=str(args.assets_base_dir.resolve()),
        seed=args.seed,
    )
    data_config = config.data.create(config.assets_dirs, config.model)
    loader = training_dataloader.create_data_loader(
        config.dataset_path,
        data_config,
        history_config=config.model.history_config,
        action_horizon=config.model.action_horizon,
        batch_size=config.batch_size,
        sharding=None,
        shuffle=True,
        num_workers=config.num_workers,
        seed=config.seed,
    )

    # The inner torch loader returns fully transformed and collated NumPy
    # batches, immediately before make_array_from_process_local_data().
    torch_loader = loader._data_loader.torch_loader
    iterator = iter(loader if args.jax_placement else torch_loader)
    fetch_times: list[float] = []
    batch_nbytes = 0
    total = args.warmup_batches + args.measure_batches
    started = time.perf_counter()
    for batch_index in range(total):
        before = time.perf_counter()
        batch = next(iterator)
        elapsed = time.perf_counter() - before
        if batch_index == 0:
            batch_nbytes = _tree_nbytes(batch)
        if batch_index >= args.warmup_batches:
            fetch_times.append(elapsed)
    wall_time = time.perf_counter() - started

    measured_total = sum(fetch_times)
    del batch
    loader._data_loader.close()
    print(f"host={os.uname().nodename}")
    print(f"dataset={Path(config.dataset_path).resolve()}")
    print(f"batch_size={args.batch_size} num_workers={args.num_workers}")
    print(f"jax_placement={args.jax_placement}")
    print(f"warmup_batches={args.warmup_batches} measure_batches={args.measure_batches}")
    print(f"batch_payload_mib={batch_nbytes / 2**20:.3f}")
    print(f"fetch_mean_s={statistics.fmean(fetch_times):.6f}")
    print(f"fetch_p50_s={_percentile(fetch_times, 50):.6f}")
    print(f"fetch_p90_s={_percentile(fetch_times, 90):.6f}")
    print(f"fetch_p95_s={_percentile(fetch_times, 95):.6f}")
    print(f"fetch_p99_s={_percentile(fetch_times, 99):.6f}")
    print(f"fetch_max_s={max(fetch_times):.6f}")
    print(f"measured_samples_per_s={args.measure_batches * args.batch_size / measured_total:.3f}")
    print(f"total_wall_s={wall_time:.3f}")


if __name__ == "__main__":
    main()
