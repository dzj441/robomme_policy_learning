from __future__ import annotations

import time
from typing import Any
import uuid

import numpy as np

from openpi_client import msgpack_numpy
from openpi_client.websocket_client_policy import WebsocketClientPolicy


PROTOCOL_VERSION = 2


def select_history_indices(
    frame_count: int,
    max_history_frames: int,
) -> np.ndarray:
    if frame_count < 1:
        raise ValueError("cannot infer without encoded history")
    if frame_count < max_history_frames:
        return np.arange(frame_count, dtype=np.int32)
    return np.linspace(
        0,
        frame_count - 1,
        max_history_frames,
        dtype=np.int32,
    )


def build_memory_packet(
    history_image_emb: list[np.ndarray | None],
    history_state: list[np.ndarray],
    history_step_indices: list[int],
    *,
    max_history_frames: int = 32,
) -> dict[str, np.ndarray]:
    """Select legacy linspace frames and right-pad a fixed-size packet."""
    frame_count = len(history_image_emb)
    if not (
        frame_count == len(history_state) == len(history_step_indices)
    ):
        raise ValueError("history image, state, and index lengths differ")

    selected = select_history_indices(frame_count, max_history_frames)
    selected_embeddings = [history_image_emb[index] for index in selected]
    if any(embedding is None for embedding in selected_embeddings):
        raise ValueError("selected history contains an unencoded frame")

    first_image = np.asarray(selected_embeddings[0])
    first_state = np.asarray(history_state[0])
    image_emb = np.zeros(
        (max_history_frames, *first_image.shape), dtype=first_image.dtype
    )
    state = np.zeros(
        (max_history_frames, *first_state.shape), dtype=first_state.dtype
    )
    frame_indices = np.zeros((max_history_frames,), dtype=np.int32)
    frame_mask = np.zeros((max_history_frames,), dtype=np.bool_)

    valid_count = selected.shape[0]
    image_emb[:valid_count] = np.stack(selected_embeddings, axis=0)
    state[:valid_count] = np.stack(
        [history_state[index] for index in selected], axis=0
    )
    frame_indices[:valid_count] = np.asarray(
        [history_step_indices[index] for index in selected], dtype=np.int32
    )
    frame_mask[:valid_count] = True
    return {
        "image_emb": image_emb,
        "state": state,
        "frame_indices": frame_indices,
        "frame_mask": frame_mask,
    }


class StatelessMMEWebsocketClientPolicy(WebsocketClientPolicy):
    """Protocol-v2 client that owns all episode history locally."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int | None = None,
        api_key: str | None = None,
        lazy_history_encode: bool = False,
        history_transport_dtype: str = "float32",
    ) -> None:
        super().__init__(host=host, port=port, api_key=api_key)
        metadata = self.get_server_metadata()
        if metadata.get("protocol_version") != PROTOCOL_VERSION:
            raise RuntimeError("server does not support stateless protocol v2")
        if metadata.get("serving_mode") != "stateless-batched":
            raise RuntimeError("server is not running in stateless-batched mode")

        self._model_fingerprint = metadata["model_fingerprint"]
        self._max_history_frames = int(metadata["max_history_frames"])
        self._max_encode_frames = int(metadata["max_encode_frames"])
        self._encode_frame_buckets = tuple(
            int(bucket)
            for bucket in metadata.get(
                "encode_frame_buckets", (1, 16, 32, 64, 128)
            )
        )
        self._tokens_per_frame = int(metadata["tokens_per_frame"])
        self._memory_image_dim = int(metadata["memory_image_dim"])
        self._state_dim = int(metadata["state_dim"])
        self._lazy_history_encode = lazy_history_encode
        self._legacy_exact_encode = bool(
            metadata.get("legacy_exact_encode", False)
        )
        if self._legacy_exact_encode and lazy_history_encode:
            raise ValueError(
                "lazy history encoding is incompatible with legacy-exact encode"
            )
        if history_transport_dtype not in ("float16", "float32"):
            raise ValueError(
                "history_transport_dtype must be 'float16' or 'float32'"
            )
        self._history_transport_dtype = np.dtype(history_transport_dtype)
        self.reset()

    @staticmethod
    def _request_id() -> str:
        return uuid.uuid4().hex

    def _exchange(self, request: dict[str, Any]) -> dict[str, Any]:
        request_id = request["request_id"]
        self._ws.send(self._packer.pack(request))
        response = self._ws.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Error in inference server:\n{response}")
        decoded = msgpack_numpy.unpackb(response)
        if decoded.get("request_id") != request_id:
            raise RuntimeError("response request_id does not match request")
        if "error" in decoded:
            raise RuntimeError(
                f"stateless server error: {decoded['error']}\n"
                f"{decoded.get('traceback', '')}"
            )
        return decoded

    def reset(self) -> dict[str, Any]:
        self._history_images: list[np.ndarray | None] = []
        self._history_image_emb: list[np.ndarray | None] = []
        self._history_state: list[np.ndarray] = []
        self._history_step_indices: list[int] = []
        self._next_step_index = 0
        self._inference_index = 0
        return {"reset_finished": True, "reset_time_ms": 0.0}

    def _encode_images(self, images: np.ndarray) -> tuple[np.ndarray, float]:
        encoded_chunks = []
        encode_time_ms = 0.0
        for start in range(0, images.shape[0], self._max_encode_frames):
            stop = min(start + self._max_encode_frames, images.shape[0])
            request = {
                "protocol_version": PROTOCOL_VERSION,
                "op": "encode",
                "request_id": self._request_id(),
                "images": images[start:stop],
                "model_fingerprint": self._model_fingerprint,
                "image_emb_dtype": self._history_transport_dtype.name,
            }
            response = self._exchange(request)
            if response.get("model_fingerprint") != self._model_fingerprint:
                raise RuntimeError("encode response model_fingerprint mismatch")
            encoded = np.asarray(
                response["image_emb"], dtype=self._history_transport_dtype
            )
            expected_shape = (
                stop - start,
                1,
                self._tokens_per_frame,
                self._memory_image_dim,
            )
            if encoded.shape != expected_shape:
                raise RuntimeError(
                    f"encode response shape {encoded.shape} != {expected_shape}"
                )
            encoded_chunks.append(encoded)
            encode_time_ms += float(response.get("encode_time_ms", 0.0))
        return np.concatenate(encoded_chunks, axis=0), encode_time_ms

    def _encode_selected_history(self) -> tuple[int, float]:
        frame_count = len(self._history_image_emb)
        selected = select_history_indices(
            frame_count, self._max_history_frames
        )
        missing = [
            int(index)
            for index in selected
            if self._history_image_emb[index] is None
        ]
        if not missing:
            return 0, 0.0

        # The server pads to one of these frame buckets. Fill otherwise wasted
        # slots with frames likely to be selected over the next few 16-action
        # chunks, caching their embeddings at no additional model cost.
        target_count = next(
            bucket
            for bucket in self._encode_frame_buckets
            if len(missing) <= bucket
        )
        chosen = set(missing)
        for lookahead in range(1, 9):
            future_selected = select_history_indices(
                frame_count + 16 * lookahead,
                self._max_history_frames,
            )
            for index in future_selected:
                index = int(index)
                if (
                    index < frame_count
                    and self._history_image_emb[index] is None
                ):
                    chosen.add(index)
                if len(chosen) >= target_count:
                    break
            if len(chosen) >= target_count:
                break
        missing = sorted(chosen)

        images = np.stack(
            [self._history_images[index] for index in missing], axis=0
        )
        encoded, encode_time_ms = self._encode_images(images)
        for index, embedding in zip(missing, encoded, strict=True):
            self._history_image_emb[index] = np.array(
                embedding, dtype=self._history_transport_dtype, copy=True
            )
            # Once cached, the raw frame is no longer needed.
            self._history_images[index] = None
        return len(missing), encode_time_ms

    def add_buffer(self, buffer: dict[str, Any]) -> dict[str, Any]:
        images = np.asarray(buffer["images"])
        states = np.asarray(buffer["state"], dtype=np.float32)
        if images.ndim != 5 or images.shape[1] != 1 or images.shape[-1] != 3:
            raise ValueError("buffer images must have shape (T,1,H,W,3)")
        if images.dtype != np.uint8:
            raise ValueError("buffer images must be uint8")
        if images.shape[0] < 1:
            raise ValueError("buffer must contain at least one frame")
        if states.shape != (images.shape[0], self._state_dim):
            raise ValueError(
                f"buffer state must have shape (T,{self._state_dim})"
            )

        start_time = time.monotonic()
        if self._lazy_history_encode:
            self._history_images.extend(
                np.array(frame, dtype=np.uint8, copy=True) for frame in images
            )
            self._history_image_emb.extend([None] * images.shape[0])
            encode_time_ms = 0.0
        else:
            encoded, encode_time_ms = self._encode_images(images)
            self._history_images.extend([None] * images.shape[0])
            self._history_image_emb.extend(
                np.array(
                    frame, dtype=self._history_transport_dtype, copy=True
                )
                for frame in encoded
            )

        self._history_state.extend(
            np.array(frame, dtype=np.float32, copy=True) for frame in states
        )
        self._history_step_indices.extend(
            range(self._next_step_index, self._next_step_index + images.shape[0])
        )
        self._next_step_index += images.shape[0]

        return {
            "add_buffer_finished": True,
            "add_buffer_time_ms": (time.monotonic() - start_time) * 1000.0,
            "encode_time_ms": encode_time_ms,
            "history_frames": len(self._history_image_emb),
        }

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        lazy_encoded_frames = 0
        lazy_encode_time_ms = 0.0
        if self._lazy_history_encode:
            lazy_encoded_frames, lazy_encode_time_ms = (
                self._encode_selected_history()
            )
        memory = build_memory_packet(
            self._history_image_emb,
            self._history_state,
            self._history_step_indices,
            max_history_frames=self._max_history_frames,
        )
        request = {
            "protocol_version": PROTOCOL_VERSION,
            "op": "infer",
            "request_id": self._request_id(),
            "observation/image": np.asarray(
                obs["observation/image"], dtype=np.uint8
            ),
            "observation/wrist_image": np.asarray(
                obs["observation/wrist_image"], dtype=np.uint8
            ),
            "observation/state": np.asarray(
                obs["observation/state"], dtype=np.float32
            ),
            "prompt": obs["prompt"],
            "memory": memory,
            "inference_index": self._inference_index,
            "model_fingerprint": self._model_fingerprint,
        }
        if obs.get("simple_subgoal") is not None:
            request["simple_subgoal"] = obs["simple_subgoal"]
        if obs.get("grounded_subgoal") is not None:
            request["grounded_subgoal"] = obs["grounded_subgoal"]

        response = self._exchange(request)
        self._inference_index += 1
        response["lazy_encoded_frames"] = lazy_encoded_frames
        response["lazy_encode_time_ms"] = lazy_encode_time_ms
        return response
