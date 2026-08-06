from __future__ import annotations

import time
from typing import Any
import uuid

import numpy as np

from openpi_client import msgpack_numpy
from openpi_client.websocket_client_policy import WebsocketClientPolicy


PROTOCOL_VERSION = 2


def build_memory_packet(
    history_image_emb: list[np.ndarray],
    history_state: list[np.ndarray],
    history_step_indices: list[int],
    *,
    max_history_frames: int = 32,
) -> dict[str, np.ndarray]:
    """Select legacy linspace frames and right-pad a fixed-size packet."""
    frame_count = len(history_image_emb)
    if frame_count == 0:
        raise ValueError("cannot infer without encoded history")
    if not (
        frame_count == len(history_state) == len(history_step_indices)
    ):
        raise ValueError("history image, state, and index lengths differ")

    if frame_count < max_history_frames:
        selected = np.arange(frame_count, dtype=np.int32)
    else:
        selected = np.linspace(
            0,
            frame_count - 1,
            max_history_frames,
            dtype=np.int32,
        )

    first_image = np.asarray(history_image_emb[0])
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
    image_emb[:valid_count] = np.stack(
        [history_image_emb[index] for index in selected], axis=0
    )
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
        self._tokens_per_frame = int(metadata["tokens_per_frame"])
        self._memory_image_dim = int(metadata["memory_image_dim"])
        self._state_dim = int(metadata["state_dim"])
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
        self._history_image_emb: list[np.ndarray] = []
        self._history_state: list[np.ndarray] = []
        self._history_step_indices: list[int] = []
        self._next_step_index = 0
        self._inference_index = 0
        return {"reset_finished": True, "reset_time_ms": 0.0}

    def add_buffer(self, buffer: dict[str, Any]) -> dict[str, Any]:
        images = np.asarray(buffer["images"])
        states = np.asarray(buffer["state"], dtype=np.float32)
        if images.ndim != 5 or images.shape[1] != 1 or images.shape[-1] != 3:
            raise ValueError("buffer images must have shape (T,1,H,W,3)")
        if images.dtype != np.uint8:
            raise ValueError("buffer images must be uint8")
        if states.shape != (images.shape[0], self._state_dim):
            raise ValueError(
                f"buffer state must have shape (T,{self._state_dim})"
            )

        start_time = time.monotonic()
        encode_time_ms = 0.0
        for start in range(0, images.shape[0], self._max_encode_frames):
            stop = min(start + self._max_encode_frames, images.shape[0])
            request = {
                "protocol_version": PROTOCOL_VERSION,
                "op": "encode",
                "request_id": self._request_id(),
                "images": images[start:stop],
                "model_fingerprint": self._model_fingerprint,
            }
            response = self._exchange(request)
            if response.get("model_fingerprint") != self._model_fingerprint:
                raise RuntimeError("encode response model_fingerprint mismatch")
            encoded = np.asarray(response["image_emb"], dtype=np.float32)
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

            self._history_image_emb.extend(
                np.array(frame, dtype=np.float32, copy=True) for frame in encoded
            )
            self._history_state.extend(
                np.array(frame, dtype=np.float32, copy=True)
                for frame in states[start:stop]
            )
            self._history_step_indices.extend(
                range(self._next_step_index, self._next_step_index + stop - start)
            )
            self._next_step_index += stop - start
            encode_time_ms += float(response.get("encode_time_ms", 0.0))

        return {
            "add_buffer_finished": True,
            "add_buffer_time_ms": (time.monotonic() - start_time) * 1000.0,
            "encode_time_ms": encode_time_ms,
            "history_frames": len(self._history_image_emb),
        }

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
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
        return response
