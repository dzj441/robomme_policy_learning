#!/usr/bin/env python3
"""Verify that a compact frame-sampling cache is bit-identical to its source."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from mme_vla_suite.training.frame_sampling_cache import FrameSamplingCache


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--random-episodes", type=int, default=32)
    parser.add_argument("--frames-per-episode", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    dataset_path = args.dataset_path.resolve()
    cache = FrameSamplingCache(args.cache_dir.resolve())
    rng = np.random.default_rng(args.seed)
    fixed = {0, cache.num_episodes - 1, int(cache.metadata["position_source_episode"])}
    random_count = min(args.random_episodes, cache.num_episodes)
    episodes = sorted(fixed | set(rng.choice(cache.num_episodes, size=random_count, replace=False).tolist()))
    compared = 0
    for episode_index in episodes:
        frame_count = cache.episode_length(episode_index)
        requested = min(args.frames_per_episode, frame_count)
        frame_indices = sorted(
            {0, frame_count - 1}
            | set(rng.choice(frame_count, size=requested, replace=False).tolist())
        )
        images, positions, states = cache.get(episode_index, frame_indices)
        for item_index, frame_index in enumerate(frame_indices):
            source_path = (
                dataset_path
                / "features"
                / f"episode_{episode_index}"
                / f"token_emb_{frame_index}.npy"
            )
            source = np.load(source_path, allow_pickle=True).item()
            comparisons = {
                "image_emb_4x4": (images[item_index], source["image_emb_4x4"]),
                "pos_emb_4x4": (positions[item_index], source["pos_emb_4x4"]),
                "state_emb": (states[item_index], source["state_emb"]),
            }
            for name, (cached, original) in comparisons.items():
                if cached.dtype != original.dtype:
                    raise AssertionError(
                        f"episode={episode_index} frame={frame_index} {name} dtype "
                        f"{cached.dtype} != {original.dtype}"
                    )
                if not np.array_equal(cached, original):
                    raise AssertionError(
                        f"episode={episode_index} frame={frame_index} {name} values differ"
                    )
            compared += 1
    print(
        f"verified_frames={compared} episodes={len(episodes)} "
        f"total_cache_frames={cache.total_frames} cache={cache.cache_dir}"
    )


if __name__ == "__main__":
    main()
