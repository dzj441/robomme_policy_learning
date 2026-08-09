"""Compact, read-only storage for RoboMME frame-sampling history features.

The original dataset stores a pickled dictionary per frame.  Frame-sampling
training only consumes the 4x4 image tokens, 4x4 positional tokens, and state,
but loading the dictionary reads all 8x8/4x4/2x2 variants.  This cache is a
bit-preserving repack of the fields already present in those dictionaries; it
does not run a model or change augmentation.
"""

from __future__ import annotations

import json
from pathlib import Path

import ml_dtypes
import numpy as np


FORMAT_NAME = "robomme-frame-sampling-history"
FORMAT_VERSION = 1
METADATA_FILENAME = "metadata.json"
COMPLETE_FILENAME = "COMPLETE"
IMAGE_FILENAME = "image_emb_4x4.bf16"
POSITION_FILENAME = "pos_emb_4x4.f32"
STATE_FILENAME = "state_emb.f64"
STATE_DTYPE_FILENAME = "episode_state_itemsize.u8"
OFFSETS_FILENAME = "episode_offsets.i64"


def load_metadata(cache_dir: str | Path) -> dict:
    path = Path(cache_dir) / METADATA_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"Frame-sampling cache metadata is missing: {path}")
    with path.open() as f:
        metadata = json.load(f)
    if metadata.get("format") != FORMAT_NAME:
        raise ValueError(f"Unexpected frame-sampling cache format in {path}: {metadata.get('format')!r}")
    if metadata.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"Unsupported frame-sampling cache version in {path}: "
            f"{metadata.get('format_version')!r}, expected {FORMAT_VERSION}"
        )
    expected_shapes = {
        "image_shape_per_frame": [1, 16, 2048],
        "position_shape_per_frame": [1, 16, 768],
        "state_shape_per_frame": [8],
    }
    for key, expected in expected_shapes.items():
        if metadata.get(key) != expected:
            raise ValueError(f"Unexpected {key} in {path}: {metadata.get(key)!r}, expected {expected!r}")
    return metadata


class FrameSamplingCache:
    """Worker-safe lazy memmaps over a completed compact history cache."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        expected_num_episodes: int | None = None,
        require_complete: bool = True,
    ):
        self.cache_dir = Path(cache_dir)
        self.metadata = load_metadata(self.cache_dir)
        self.num_episodes = int(self.metadata["num_episodes"])
        self.total_frames = int(self.metadata["total_frames"])
        self.max_episode_frames = int(self.metadata["max_episode_frames"])
        if expected_num_episodes is not None and self.num_episodes != expected_num_episodes:
            raise ValueError(
                f"Frame cache has {self.num_episodes} episodes, expected {expected_num_episodes}"
            )
        if require_complete and not (self.cache_dir / COMPLETE_FILENAME).is_file():
            raise RuntimeError(f"Frame-sampling cache is incomplete: {self.cache_dir / COMPLETE_FILENAME} is missing")
        self._validate_file_sizes()
        self._images = None
        self._positions = None
        self._states = None
        self._state_itemsize = None
        self._offsets = None

    def __getstate__(self):
        state = self.__dict__.copy()
        for name in ("_images", "_positions", "_states", "_state_itemsize", "_offsets"):
            state[name] = None
        return state

    def _expected_sizes(self) -> dict[str, int]:
        return {
            IMAGE_FILENAME: self.total_frames * 1 * 16 * 2048 * 2,
            POSITION_FILENAME: self.max_episode_frames * 1 * 16 * 768 * 4,
            STATE_FILENAME: self.total_frames * 8 * 8,
            STATE_DTYPE_FILENAME: self.num_episodes,
            OFFSETS_FILENAME: (self.num_episodes + 1) * 8,
        }

    def _validate_file_sizes(self) -> None:
        for filename, expected_size in self._expected_sizes().items():
            path = self.cache_dir / filename
            if not path.is_file():
                raise FileNotFoundError(f"Frame-sampling cache file is missing: {path}")
            actual_size = path.stat().st_size
            if actual_size != expected_size:
                raise RuntimeError(f"Cache file {path} has {actual_size} bytes, expected {expected_size}")

    def _ensure_open(self) -> None:
        if self._images is not None:
            return
        # Construct into locals and publish the image map (our readiness
        # sentinel) last so concurrent loader threads never observe a
        # partially initialized cache.
        images = np.memmap(
            self.cache_dir / IMAGE_FILENAME,
            mode="r",
            dtype="<u2",
            shape=(self.total_frames, 1, 16, 2048),
        )
        positions = np.memmap(
            self.cache_dir / POSITION_FILENAME,
            mode="r",
            dtype="<f4",
            shape=(self.max_episode_frames, 1, 16, 768),
        )
        states = np.memmap(
            self.cache_dir / STATE_FILENAME,
            mode="r",
            dtype="<f8",
            shape=(self.total_frames, 8),
        )
        state_itemsize = np.memmap(
            self.cache_dir / STATE_DTYPE_FILENAME,
            mode="r",
            dtype="u1",
            shape=(self.num_episodes,),
        )
        offsets = np.memmap(
            self.cache_dir / OFFSETS_FILENAME,
            mode="r",
            dtype="<i8",
            shape=(self.num_episodes + 1,),
        )
        self._positions = positions
        self._states = states
        self._state_itemsize = state_itemsize
        self._offsets = offsets
        self._images = images

    def episode_length(self, episode_index: int) -> int:
        self._ensure_open()
        if episode_index < 0 or episode_index >= self.num_episodes:
            raise IndexError(f"episode {episode_index} is outside [0, {self.num_episodes})")
        return int(self._offsets[episode_index + 1] - self._offsets[episode_index])

    def get(self, episode_index: int, frame_indices: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return exact image/position/state arrays in the requested order."""
        self._ensure_open()
        episode_length = self.episode_length(episode_index)
        indices = np.asarray(frame_indices, dtype=np.int64)
        if indices.ndim != 1:
            raise ValueError(f"frame indices must be one-dimensional, got {indices.shape}")
        if indices.size == 0:
            raise ValueError("at least one history frame is required")
        if int(indices.min()) < 0 or int(indices.max()) >= episode_length:
            raise IndexError(
                f"episode {episode_index} has {episode_length} frames, requested "
                f"[{int(indices.min())}, {int(indices.max())}]"
            )
        global_indices = int(self._offsets[episode_index]) + indices
        image_bits = np.asarray(self._images[global_indices])
        images = image_bits.view(ml_dtypes.bfloat16)
        positions = np.asarray(self._positions[indices])
        states_f64 = np.asarray(self._states[global_indices])
        state_itemsize = int(self._state_itemsize[episode_index])
        if state_itemsize == 4:
            states = states_f64.astype(np.float32)
        elif state_itemsize == 8:
            states = states_f64
        else:
            raise RuntimeError(f"episode {episode_index} has invalid cached state itemsize {state_itemsize}")
        return images, positions, states

    def gather_history_dict(self, episode_index: int, frame_indices: list[int]) -> dict[int, dict[str, np.ndarray]]:
        images, positions, states = self.get(episode_index, frame_indices)
        return {
            frame_index: {
                "image_emb_4x4": images[item_index],
                "pos_emb_4x4": positions[item_index],
                "state_emb": states[item_index],
            }
            for item_index, frame_index in enumerate(frame_indices)
        }
