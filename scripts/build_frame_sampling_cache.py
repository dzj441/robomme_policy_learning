#!/usr/bin/env python3
"""Repack existing RoboMME frame-sampling features into contiguous arrays.

No neural network is evaluated.  The bfloat16 token bits and floating-point
values are copied from ``features/episode_*/token_emb_*.npy``.  The build is
resumable at episode granularity and multiple processes write disjoint ranges.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time

import ml_dtypes
import numpy as np

from mme_vla_suite.training.frame_sampling_cache import COMPLETE_FILENAME
from mme_vla_suite.training.frame_sampling_cache import FORMAT_NAME
from mme_vla_suite.training.frame_sampling_cache import FORMAT_VERSION
from mme_vla_suite.training.frame_sampling_cache import IMAGE_FILENAME
from mme_vla_suite.training.frame_sampling_cache import METADATA_FILENAME
from mme_vla_suite.training.frame_sampling_cache import OFFSETS_FILENAME
from mme_vla_suite.training.frame_sampling_cache import POSITION_FILENAME
from mme_vla_suite.training.frame_sampling_cache import STATE_DTYPE_FILENAME
from mme_vla_suite.training.frame_sampling_cache import STATE_FILENAME
from mme_vla_suite.training.frame_sampling_cache import load_metadata


IMAGE_SHAPE = (1, 16, 2048)
POSITION_SHAPE = (1, 16, 768)
STATE_SHAPE = (8,)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Build an incomplete prefix cache for implementation validation only.",
    )
    return parser.parse_args()


def _atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(temporary, path)


def _episode_layout(feature_dir: Path, max_episodes: int | None = None) -> tuple[list[int], np.ndarray]:
    episode_paths = sorted(
        (path for path in feature_dir.glob("episode_*") if path.is_dir()),
        key=lambda path: int(path.name.removeprefix("episode_")),
    )
    episode_ids = [int(path.name.removeprefix("episode_")) for path in episode_paths]
    if episode_ids != list(range(len(episode_ids))):
        raise RuntimeError("feature episode directories must be contiguous and start at episode_0")
    if max_episodes is not None:
        if max_episodes <= 0:
            raise ValueError("--max-episodes must be positive")
        episode_paths = episode_paths[:max_episodes]

    counts: list[int] = []
    for episode_id, episode_path in enumerate(episode_paths):
        frame_ids = sorted(
            int(entry.name.removeprefix("token_emb_").removesuffix(".npy"))
            for entry in os.scandir(episode_path)
            if entry.is_file() and entry.name.startswith("token_emb_") and entry.name.endswith(".npy")
        )
        if frame_ids != list(range(len(frame_ids))):
            raise RuntimeError(f"{episode_path} frame files must be contiguous and start at token_emb_0.npy")
        counts.append(len(frame_ids))
    offsets = np.zeros(len(counts) + 1, dtype="<i8")
    offsets[1:] = np.cumsum(np.asarray(counts, dtype=np.int64))
    return counts, offsets


def _expected_sizes(total_frames: int, num_episodes: int, max_episode_frames: int) -> dict[str, int]:
    return {
        IMAGE_FILENAME: total_frames * int(np.prod(IMAGE_SHAPE)) * 2,
        POSITION_FILENAME: max_episode_frames * int(np.prod(POSITION_SHAPE)) * 4,
        STATE_FILENAME: total_frames * int(np.prod(STATE_SHAPE)) * 8,
        STATE_DTYPE_FILENAME: num_episodes,
        OFFSETS_FILENAME: (num_episodes + 1) * 8,
    }


def _initialize_cache(dataset_path: Path, cache_dir: Path, counts: list[int], offsets: np.ndarray) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    total_frames = int(offsets[-1])
    max_episode_frames = max(counts)
    position_source_episode = counts.index(max_episode_frames)
    metadata = {
        "format": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        "source_dataset": str(dataset_path.resolve()),
        "num_episodes": len(counts),
        "total_frames": total_frames,
        "max_episode_frames": max_episode_frames,
        "position_source_episode": position_source_episode,
        "image_shape_per_frame": list(IMAGE_SHAPE),
        "position_shape_per_frame": list(POSITION_SHAPE),
        "state_shape_per_frame": list(STATE_SHAPE),
        "image_dtype": "bfloat16-bits-little-endian",
        "position_dtype": "float32-little-endian",
        "state_storage_dtype": "float64-little-endian",
        "episode_frame_counts": counts,
    }
    metadata_path = cache_dir / METADATA_FILENAME
    if metadata_path.exists():
        existing = load_metadata(cache_dir)
        for key, expected in metadata.items():
            if existing.get(key) != expected:
                raise RuntimeError(
                    f"Existing cache metadata differs at {key}: {existing.get(key)!r} != {expected!r}"
                )
    else:
        _atomic_json(metadata_path, metadata)

    for filename, expected_size in _expected_sizes(total_frames, len(counts), max_episode_frames).items():
        path = cache_dir / filename
        if path.exists():
            if path.stat().st_size != expected_size:
                raise RuntimeError(f"Existing cache file {path} has the wrong size")
        else:
            with path.open("wb") as f:
                f.truncate(expected_size)

    offsets_path = cache_dir / OFFSETS_FILENAME
    offsets_map = np.memmap(offsets_path, mode="r+", dtype="<i8", shape=offsets.shape)
    offsets_map[:] = offsets
    offsets_map.flush()
    (cache_dir / "episodes.done").mkdir(exist_ok=True)
    return metadata


def _copy_episode(
    dataset_path: str,
    cache_dir: str,
    episode_index: int,
    frame_count: int,
    global_offset: int,
    total_frames: int,
    max_episode_frames: int,
    position_source_episode: int,
) -> tuple[int, int, float]:
    started = time.perf_counter()
    dataset_path_obj = Path(dataset_path)
    cache_dir_obj = Path(cache_dir)
    done_path = cache_dir_obj / "episodes.done" / f"{episode_index:06d}"
    if done_path.is_file():
        return episode_index, frame_count, 0.0

    image_buffer = np.empty((frame_count, *IMAGE_SHAPE), dtype="<u2")
    state_buffer = np.empty((frame_count, *STATE_SHAPE), dtype="<f8")
    position_buffer = (
        np.empty((frame_count, *POSITION_SHAPE), dtype="<f4")
        if episode_index == position_source_episode
        else None
    )
    state_itemsize = None
    episode_dir = dataset_path_obj / "features" / f"episode_{episode_index}"
    for frame_index in range(frame_count):
        path = episode_dir / f"token_emb_{frame_index}.npy"
        values = np.load(path, allow_pickle=True).item()
        image = np.asarray(values["image_emb_4x4"])
        position = np.asarray(values["pos_emb_4x4"])
        state = np.asarray(values["state_emb"])
        if image.shape != IMAGE_SHAPE or image.dtype != ml_dtypes.bfloat16:
            raise RuntimeError(f"{path} image_emb_4x4 has {image.shape}/{image.dtype}")
        if position.shape != POSITION_SHAPE or position.dtype != np.float32:
            raise RuntimeError(f"{path} pos_emb_4x4 has {position.shape}/{position.dtype}")
        if state.shape != STATE_SHAPE or state.dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise RuntimeError(f"{path} state_emb has {state.shape}/{state.dtype}")
        if state_itemsize is None:
            state_itemsize = state.dtype.itemsize
        elif state.dtype.itemsize != state_itemsize:
            raise RuntimeError(f"episode {episode_index} mixes state dtypes")
        image_buffer[frame_index] = image.view(np.uint16)
        state_buffer[frame_index] = state
        if position_buffer is not None:
            position_buffer[frame_index] = position

    image_map = np.memmap(
        cache_dir_obj / IMAGE_FILENAME,
        mode="r+",
        dtype="<u2",
        offset=global_offset * int(np.prod(IMAGE_SHAPE)) * 2,
        shape=image_buffer.shape,
    )
    image_map[:] = image_buffer
    image_map.flush()
    state_map = np.memmap(
        cache_dir_obj / STATE_FILENAME,
        mode="r+",
        dtype="<f8",
        offset=global_offset * int(np.prod(STATE_SHAPE)) * 8,
        shape=state_buffer.shape,
    )
    state_map[:] = state_buffer
    state_map.flush()
    if position_buffer is not None:
        position_map = np.memmap(
            cache_dir_obj / POSITION_FILENAME,
            mode="r+",
            dtype="<f4",
            shape=(max_episode_frames, *POSITION_SHAPE),
        )
        position_map[:] = position_buffer
        position_map.flush()
    dtype_map = np.memmap(
        cache_dir_obj / STATE_DTYPE_FILENAME,
        mode="r+",
        dtype="u1",
        offset=episode_index,
        shape=(1,),
    )
    dtype_map[0] = state_itemsize
    dtype_map.flush()
    done_path.write_text(f"frames={frame_count}\n")
    return episode_index, frame_count, time.perf_counter() - started


def main() -> None:
    args = _parse_args()
    if args.workers <= 0:
        raise ValueError("--workers must be positive")
    dataset_path = args.dataset_path.resolve()
    cache_dir = args.cache_dir.resolve()
    feature_dir = dataset_path / "features"
    if not feature_dir.is_dir():
        raise FileNotFoundError(f"Feature directory is missing: {feature_dir}")
    counts, offsets = _episode_layout(feature_dir, args.max_episodes)
    metadata = _initialize_cache(dataset_path, cache_dir, counts, offsets)
    complete_path = cache_dir / COMPLETE_FILENAME
    if complete_path.is_file():
        print(f"Cache is already complete: {cache_dir}")
        return

    pending = [
        episode_index
        for episode_index in range(len(counts))
        if not (cache_dir / "episodes.done" / f"{episode_index:06d}").is_file()
    ]
    print(
        f"Building {len(pending)}/{len(counts)} episodes with {args.workers} workers; "
        f"frames={int(offsets[-1])}, compact_image_GiB={int(offsets[-1]) * np.prod(IMAGE_SHAPE) * 2 / 2**30:.3f}"
    )
    started = time.perf_counter()
    completed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                _copy_episode,
                str(dataset_path),
                str(cache_dir),
                episode_index,
                counts[episode_index],
                int(offsets[episode_index]),
                int(offsets[-1]),
                int(metadata["max_episode_frames"]),
                int(metadata["position_source_episode"]),
            ): episode_index
            for episode_index in pending
        }
        for future in as_completed(futures):
            episode_index, frame_count, episode_seconds = future.result()
            completed += 1
            if completed % 25 == 0 or completed == len(pending):
                elapsed = time.perf_counter() - started
                print(
                    f"completed={completed}/{len(pending)} last_episode={episode_index} "
                    f"frames={frame_count} last_s={episode_seconds:.2f} elapsed_s={elapsed:.1f}",
                    flush=True,
                )

    state_itemsize = np.memmap(
        cache_dir / STATE_DTYPE_FILENAME,
        mode="r",
        dtype="u1",
        shape=(len(counts),),
    )
    invalid = np.flatnonzero((state_itemsize != 4) & (state_itemsize != 8))
    if invalid.size:
        raise RuntimeError(f"invalid state dtype markers for episodes: {invalid[:20].tolist()}")
    complete_path.write_text(
        f"episodes={len(counts)}\nframes={int(offsets[-1])}\nbuild_seconds={time.perf_counter() - started:.3f}\n"
    )
    print(f"Frame-sampling cache complete: {cache_dir}")


if __name__ == "__main__":
    main()
