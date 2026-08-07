from __future__ import annotations

from collections.abc import Sequence
import logging
import time
from typing import Any

import einops
import jax
import jax.numpy as jnp
import numpy as np

from openpi import transforms as _transforms
from openpi.shared import image_tools
from openpi.shared import nnx_utils

from mme_vla_suite.models.integration.history_observation import HistAugObservation
from mme_vla_suite.models.integration.history_pi0 import HistoryPi0
from mme_vla_suite.shared.data_utils import pool_tokens_to_size
from mme_vla_suite.shared.posemb_3d import PosEmb3D


PROTOCOL_VERSION = 2
ENCODE_FRAME_BUCKETS = (1, 16, 32, 64, 128)


class StatelessProtocolError(ValueError):
    """Raised when a protocol-v2 request is malformed or incompatible."""


class StatelessMMEVLAPolicy:
    """Frame-sampling MME-VLA policy with no episode or client state.

    The only mutable fields are aggregate serving counters. Episode history and
    inference indices are supplied in every request, so no client can reset or
    otherwise influence another client.
    """

    def __init__(
        self,
        model: HistoryPi0,
        *,
        seed: int = 42,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        norm_stats: dict[str, _transforms.NormStats] | None = None,
        use_quantiles: bool = False,
        model_fingerprint: str,
        max_position_steps: int = 4096,
        max_encode_frames: int = 128,
        max_inferences_per_episode: int = 256,
        legacy_exact_encode: bool = False,
    ) -> None:
        self._model = model
        self._seed = seed
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        if "noise" in self._sample_kwargs:
            raise ValueError("sample_kwargs must not contain noise in stateless mode")

        self.config = model.history_config
        self._validate_history_config()

        if norm_stats is None or "state" not in norm_stats:
            raise ValueError("state normalization statistics are required")
        self.state_norm_stats = norm_stats["state"]
        self.use_quantiles = use_quantiles

        self._sample_actions = nnx_utils.module_jit(model.sample_actions)
        self._vision_encode = nnx_utils.module_jit(model.vision_encode)

        self.model_fingerprint = model_fingerprint
        self.max_position_steps = max_position_steps
        self.max_encode_frames = max_encode_frames
        self.max_inferences_per_episode = max_inferences_per_episode
        self.legacy_exact_encode = legacy_exact_encode
        self.max_history_frames = self.config.budget // (
            self.config.num_views * self.config.token_per_image
        )
        self.tokens_per_frame = self.config.num_views * self.config.token_per_image

        # Match MemoryBuffer(max_steps=4096) exactly. Padded frame positions are
        # explicitly zeroed later; indexing frame zero is not equivalent.
        pos_embedder = PosEmb3D(dim=self.config.memory_feature.pos.input_dim)
        self._position_table = np.asarray(
            pos_embedder(jnp.arange(max_position_steps), 4), dtype=np.float32
        )

        # Reproduce legacy reset()+split() RNG semantics, while making each
        # request key a pure function of (model seed, inference index).
        def split_key(carry, _):
            carry, sample_key = jax.random.split(carry)
            return carry, sample_key

        _, self._sample_keys = jax.lax.scan(
            split_key,
            jax.random.key(seed),
            xs=None,
            length=max_inferences_per_episode,
        )

        action_horizon = model.action_horizon
        action_dim = model.action_dim
        self._noise_from_keys = jax.jit(
            jax.vmap(
                lambda key: jax.random.normal(key, (action_horizon, action_dim))
            )
        )

        self.forward_count = 0
        self.logical_infer_count = 0
        self.encoded_frame_count = 0

        self._metadata = {
            **(metadata or {}),
            "protocol_version": PROTOCOL_VERSION,
            "serving_mode": "stateless-batched",
            "model_fingerprint": model_fingerprint,
            "model_seed": seed,
            "max_history_frames": self.max_history_frames,
            "tokens_per_frame": self.tokens_per_frame,
            "memory_image_dim": self.config.memory_feature.img.input_dim,
            "position_dim": self.config.memory_feature.pos.input_dim,
            "state_dim": self.config.memory_feature.state.input_dim,
            "max_position_steps": max_position_steps,
            "max_encode_frames": max_encode_frames,
            "encode_frame_buckets": (
                () if legacy_exact_encode else ENCODE_FRAME_BUCKETS
            ),
            "max_inferences_per_episode": max_inferences_per_episode,
            "legacy_exact_encode": legacy_exact_encode,
        }

    def _validate_history_config(self) -> None:
        config = self.config
        if config is None:
            raise ValueError("stateless batching requires a history configuration")
        if config.representation_type != "perceptual":
            raise ValueError(
                "stateless batching currently supports perceptual memory only"
            )
        if config.perceptual_memory.type != "frame_sampling":
            raise ValueError(
                "stateless batching currently supports frame_sampling only"
            )
        if config.num_views != 1:
            raise ValueError("stateless batching currently requires num_views=1")
        if config.token_per_image != 16:
            raise ValueError(
                "stateless batching currently requires token_per_image=16"
            )
        if config.budget % (config.num_views * config.token_per_image) != 0:
            raise ValueError("history token budget must contain whole frames")

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    def _normalize_state(self, state: np.ndarray) -> np.ndarray:
        if self.use_quantiles:
            return (
                (state - self.state_norm_stats.q01)
                / (self.state_norm_stats.q99 - self.state_norm_stats.q01 + 1e-6)
                * 2.0
                - 1.0
            )
        return (state - self.state_norm_stats.mean) / (
            self.state_norm_stats.std + 1e-6
        )

    def _encode_bucket_size(self, frame_count: int) -> int:
        if self.legacy_exact_encode:
            return frame_count
        for bucket in ENCODE_FRAME_BUCKETS:
            if frame_count <= bucket:
                return bucket
        raise StatelessProtocolError("encode request contains more than 128 frames")

    def encode_frames(self, images: np.ndarray) -> np.ndarray:
        """Encode front-view frames into the legacy 4x4 SigLIP token grid."""
        images = np.asarray(images)
        if images.dtype != np.uint8:
            raise StatelessProtocolError(
                f"encode images must be uint8, got {images.dtype}"
            )
        if images.ndim != 5 or images.shape[1] != self.config.num_views:
            raise StatelessProtocolError(
                "encode images must have shape (T, 1, H, W, 3)"
            )
        if images.shape[-1] != 3:
            raise StatelessProtocolError("encode images must have three channels")
        frame_count = images.shape[0]
        if frame_count < 1 or frame_count > self.max_encode_frames:
            raise StatelessProtocolError(
                f"encode frame count must be in [1, {self.max_encode_frames}]"
            )

        bucket_size = self._encode_bucket_size(frame_count)
        if bucket_size != frame_count:
            padded = np.empty(
                (bucket_size, *images.shape[1:]), dtype=images.dtype
            )
            padded[:frame_count] = images
            padded[frame_count:] = images[-1]
            images = padded

        t, v, _, _, _ = images.shape
        image_jnp = jnp.asarray(images.astype(np.float32) / 255.0 * 2.0 - 1.0)
        image_jnp = einops.rearrange(image_jnp, "t v h w c -> (t v) h w c")
        image_jnp = image_tools.resize_with_pad(image_jnp, 224, 224)
        image_jnp = einops.rearrange(
            image_jnp, "(t v) h w c -> t v h w c", t=t, v=v
        )
        output_emb = self._vision_encode(image_jnp)
        pooled = pool_tokens_to_size(
            output_emb,
            self.config.token_per_image,
            pool_type=self.config.pool_type,
        )
        encoded = np.asarray(jax.device_get(pooled[:frame_count]), dtype=np.float32)
        self.encoded_frame_count += frame_count
        return encoded

    def validate_infer_request(self, request: dict[str, Any]) -> None:
        if request.get("protocol_version") != PROTOCOL_VERSION:
            raise StatelessProtocolError("unsupported protocol_version")
        if request.get("op") != "infer":
            raise StatelessProtocolError("expected op='infer'")
        if request.get("model_fingerprint") != self.model_fingerprint:
            raise StatelessProtocolError("model_fingerprint mismatch")
        if not isinstance(request.get("request_id"), str):
            raise StatelessProtocolError("request_id must be a string")
        if not isinstance(request.get("prompt"), str):
            raise StatelessProtocolError("prompt must be a string")

        image = np.asarray(request.get("observation/image"))
        wrist_image = np.asarray(request.get("observation/wrist_image"))
        state = np.asarray(request.get("observation/state"))
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise StatelessProtocolError(
                "observation/image must be uint8[H,W,3]"
            )
        if (
            wrist_image.ndim != 3
            or wrist_image.shape[-1] != 3
            or wrist_image.dtype != np.uint8
        ):
            raise StatelessProtocolError(
                "observation/wrist_image must be uint8[H,W,3]"
            )
        if state.shape != (self.config.memory_feature.state.input_dim,):
            raise StatelessProtocolError(
                f"observation/state must have shape ({self.config.memory_feature.state.input_dim},)"
            )
        if not np.isfinite(state).all():
            raise StatelessProtocolError("observation/state contains NaN or Inf")

        memory = request.get("memory")
        if not isinstance(memory, dict):
            raise StatelessProtocolError("memory must be a mapping")
        expected_image_shape = (
            self.max_history_frames,
            self.config.num_views,
            self.config.token_per_image,
            self.config.memory_feature.img.input_dim,
        )
        image_emb = np.asarray(memory.get("image_emb"))
        memory_state = np.asarray(memory.get("state"))
        frame_indices = np.asarray(memory.get("frame_indices"))
        frame_mask = np.asarray(memory.get("frame_mask"))
        if image_emb.shape != expected_image_shape:
            raise StatelessProtocolError(
                f"memory.image_emb must have shape {expected_image_shape}"
            )
        if memory_state.shape != (
            self.max_history_frames,
            self.config.memory_feature.state.input_dim,
        ):
            raise StatelessProtocolError("memory.state has an invalid shape")
        if frame_indices.shape != (self.max_history_frames,):
            raise StatelessProtocolError("memory.frame_indices has an invalid shape")
        if frame_mask.shape != (self.max_history_frames,):
            raise StatelessProtocolError("memory.frame_mask has an invalid shape")
        if not np.issubdtype(image_emb.dtype, np.floating):
            raise StatelessProtocolError("memory.image_emb must be floating point")
        if not np.issubdtype(memory_state.dtype, np.floating):
            raise StatelessProtocolError("memory.state must be floating point")
        if frame_mask.dtype != np.bool_:
            raise StatelessProtocolError("memory.frame_mask must be bool")
        if not np.issubdtype(frame_indices.dtype, np.integer):
            raise StatelessProtocolError("memory.frame_indices must be integer")
        if not frame_mask.any():
            raise StatelessProtocolError("memory.frame_mask has no valid frame")
        valid_indices = frame_indices[frame_mask]
        if np.any(valid_indices < 0) or np.any(
            valid_indices >= self.max_position_steps
        ):
            raise StatelessProtocolError("valid frame index is out of range")
        if not np.isfinite(image_emb).all() or not np.isfinite(memory_state).all():
            raise StatelessProtocolError("memory contains NaN or Inf")

        inference_index = request.get("inference_index")
        if (
            not isinstance(inference_index, int)
            or isinstance(inference_index, bool)
            or inference_index < 0
            or inference_index >= self.max_inferences_per_episode
        ):
            raise StatelessProtocolError(
                "inference_index is outside the supported range"
            )

    def _prepare_request(self, request: dict[str, Any]) -> dict[str, Any]:
        memory = request["memory"]
        image_emb = np.asarray(memory["image_emb"], dtype=np.float32)
        memory_state = np.asarray(memory["state"], dtype=np.float32)
        frame_indices = np.asarray(memory["frame_indices"], dtype=np.int32)
        frame_mask = np.asarray(memory["frame_mask"], dtype=np.bool_)

        frame_pos_emb = self._position_table[frame_indices].copy()
        frame_pos_emb[~frame_mask] = 0.0

        static_image_emb = image_emb.reshape(
            self.config.budget, self.config.memory_feature.img.input_dim
        )
        static_pos_emb = frame_pos_emb.reshape(
            self.config.budget, self.config.memory_feature.pos.input_dim
        )
        static_state_emb = np.repeat(
            memory_state, self.tokens_per_frame, axis=0
        )
        static_mask = np.repeat(frame_mask, self.tokens_per_frame)

        inputs: dict[str, Any] = {
            "observation/image": request["observation/image"],
            "observation/wrist_image": request["observation/wrist_image"],
            "observation/state": request["observation/state"],
            "prompt": request["prompt"],
            "simple_subgoal": request.get("simple_subgoal"),
            "grounded_subgoal": request.get("grounded_subgoal"),
            "static_image_emb": static_image_emb,
            "static_pos_emb": static_pos_emb,
            # Legacy order is pad raw state -> repeat -> normalize.
            "static_state_emb": self._normalize_state(static_state_emb),
            "static_mask": static_mask,
        }
        return self._input_transform(inputs)

    @staticmethod
    def _bucket_size(actual_size: int, allowed_buckets: Sequence[int]) -> int:
        for bucket in allowed_buckets:
            if actual_size <= bucket:
                return bucket
        raise StatelessProtocolError(
            f"batch of {actual_size} exceeds configured maximum {max(allowed_buckets)}"
        )

    def infer_batch(
        self,
        requests: list[dict[str, Any]],
        *,
        batch_buckets: Sequence[int] = (1, 2, 4),
    ) -> list[dict[str, Any]]:
        """Run one real model forward for all logical requests."""
        if not requests:
            return []
        for request in requests:
            self.validate_infer_request(request)

        actual_size = len(requests)
        bucket_size = self._bucket_size(actual_size, batch_buckets)
        padded_requests = [*requests]
        padded_requests.extend([requests[-1]] * (bucket_size - actual_size))

        prepared = [self._prepare_request(request) for request in padded_requests]
        batched = jax.tree.map(
            lambda *values: np.stack(values, axis=0), *prepared
        )
        batched = jax.tree.map(jnp.asarray, batched)
        # The wire format uses fp32 because msgpack cannot represent bfloat16.
        # Casting back is exact and matches the legacy MemoryBuffer cache dtype.
        batched["static_image_emb"] = jnp.asarray(
            batched["static_image_emb"], dtype=jnp.bfloat16
        )
        observation = HistAugObservation.from_dict(batched)

        inference_indices = np.asarray(
            [request["inference_index"] for request in padded_requests],
            dtype=np.int32,
        )
        sample_keys = self._sample_keys[jnp.asarray(inference_indices)]

        start_time = time.monotonic()
        if bucket_size == 1:
            # Preserve the legacy B=1 executable exactly. Supplying an explicit
            # noise tensor is mathematically equivalent, but changes the JAX
            # graph enough to move BF16 action values by roughly 1e-3. Those
            # small differences can flip episodes near a success threshold.
            # The legacy wrapper passes sample_rng directly and lets
            # sample_actions create its own (1, horizon, dim) noise tensor.
            actions = self._sample_actions(
                sample_keys[0], observation, **self._sample_kwargs
            )
        else:
            # A batch needs one key per logical request so its result cannot
            # depend on request order or the other members of the batch.
            noise = self._noise_from_keys(sample_keys)
            actions = self._sample_actions(
                jax.random.key(0),
                observation,
                noise=noise,
                **self._sample_kwargs,
            )
        actions, states = jax.device_get((actions, observation.state))
        infer_time_ms = (time.monotonic() - start_time) * 1000.0

        self.forward_count += 1
        self.logical_infer_count += actual_size
        logging.info(
            "stateless forward=%d logical_requests=%d batch=%d bucket=%d infer_ms=%.1f",
            self.forward_count,
            self.logical_infer_count,
            actual_size,
            bucket_size,
            infer_time_ms,
        )

        results: list[dict[str, Any]] = []
        for index, request in enumerate(requests):
            output = {
                "state": np.asarray(states[index]),
                "actions": np.asarray(actions[index]),
            }
            output = self._output_transform(output)
            output.update(
                {
                    "request_id": request["request_id"],
                    "infer_time_ms": infer_time_ms,
                    "batch_size": actual_size,
                    "batch_bucket_size": bucket_size,
                    "model_forward_count": self.forward_count,
                }
            )
            results.append(output)
        return results

    def warmup(self, batch_sizes: Sequence[int] = (1,)) -> None:
        """Compile serving executables with a fixed synthetic request.

        Run this once in an isolated process before launching parallel servers
        into a shared persistent JAX cache. That prevents concurrent GPU
        autotuning from selecting numerically different executables.
        """
        batch_sizes = tuple(sorted(set(int(size) for size in batch_sizes)))
        if not batch_sizes or batch_sizes[0] < 1:
            raise ValueError("warmup batch sizes must be positive")

        dummy_images = np.zeros((1, 1, 256, 256, 3), dtype=np.uint8)
        encoded = self.encode_frames(dummy_images)
        memory_image_emb = np.zeros(
            (
                self.max_history_frames,
                self.config.num_views,
                self.config.token_per_image,
                self.config.memory_feature.img.input_dim,
            ),
            dtype=np.float32,
        )
        memory_image_emb[0] = encoded[0]
        memory_state = np.zeros(
            (
                self.max_history_frames,
                self.config.memory_feature.state.input_dim,
            ),
            dtype=np.float32,
        )
        frame_indices = np.zeros((self.max_history_frames,), dtype=np.int32)
        frame_mask = np.zeros((self.max_history_frames,), dtype=np.bool_)
        frame_mask[0] = True
        request = {
            "protocol_version": PROTOCOL_VERSION,
            "op": "infer",
            "request_id": "warmup",
            "observation/image": dummy_images[0, 0],
            "observation/wrist_image": dummy_images[0, 0],
            "observation/state": np.zeros(
                (self.config.memory_feature.state.input_dim,), dtype=np.float32
            ),
            "prompt": "perform the task",
            "memory": {
                "image_emb": memory_image_emb,
                "state": memory_state,
                "frame_indices": frame_indices,
                "frame_mask": frame_mask,
            },
            "inference_index": 0,
            "model_fingerprint": self.model_fingerprint,
        }

        for batch_size in batch_sizes:
            requests = [
                {
                    **request,
                    "request_id": f"warmup-{batch_size}-{index}",
                }
                for index in range(batch_size)
            ]
            self.infer_batch(requests, batch_buckets=(batch_size,))

        self.forward_count = 0
        self.logical_infer_count = 0
        self.encoded_frame_count = 0
