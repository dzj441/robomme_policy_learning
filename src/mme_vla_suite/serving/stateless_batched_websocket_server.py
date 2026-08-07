from __future__ import annotations

import asyncio
import concurrent.futures
import http
import logging
import traceback
from typing import Any

import numpy as np
from openpi_client import msgpack_numpy
import websockets
import websockets.asyncio.server as _server

from mme_vla_suite.policies.stateless_policy import PROTOCOL_VERSION
from mme_vla_suite.policies.stateless_policy import StatelessMMEVLAPolicy
from mme_vla_suite.serving.dynamic_batcher import DynamicBatcher
from mme_vla_suite.serving.dynamic_encode_batcher import DynamicEncodeBatcher


logger = logging.getLogger(__name__)


class StatelessBatchedWebsocketPolicyServer:
    """Protocol-v2 WebSocket server with one serialized JAX execution lane."""

    def __init__(
        self,
        policy: StatelessMMEVLAPolicy,
        host: str = "0.0.0.0",
        port: int | None = None,
        *,
        max_batch_size: int = 2,
        max_wait_ms: float = 15.0,
        max_queue_size: int = 256,
        batch_buckets: tuple[int, ...] = (1, 2, 4),
        encode_max_batch_size: int = 1,
        encode_max_wait_ms: float = 0.0,
        encode_max_total_frames: int = 128,
    ) -> None:
        self._policy = policy
        self._host = host
        self._port = port
        self._max_batch_size = max_batch_size
        self._max_wait_ms = max_wait_ms
        self._max_queue_size = max_queue_size
        self._batch_buckets = batch_buckets
        self._encode_max_batch_size = encode_max_batch_size
        self._encode_max_wait_ms = encode_max_wait_ms
        self._encode_max_total_frames = encode_max_total_frames
        if policy.legacy_exact_encode and encode_max_batch_size != 1:
            raise ValueError(
                "legacy-exact encode requires encode_max_batch_size=1"
            )
        self._executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._batcher: DynamicBatcher | None = None
        self._encode_batcher: DynamicEncodeBatcher | None = None
        logging.getLogger("websockets.server").setLevel(logging.INFO)

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self) -> None:
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="mme-jax",
        )
        execution_lock = asyncio.Lock()
        self._batcher = DynamicBatcher(
            self._policy.infer_batch,
            self._executor,
            max_batch_size=self._max_batch_size,
            max_wait_ms=self._max_wait_ms,
            max_queue_size=self._max_queue_size,
            batch_buckets=self._batch_buckets,
            execution_lock=execution_lock,
        )
        self._batcher.start()
        self._encode_batcher = DynamicEncodeBatcher(
            self._policy.encode_frames,
            self._executor,
            max_batch_size=self._encode_max_batch_size,
            max_wait_ms=self._encode_max_wait_ms,
            max_total_frames=self._encode_max_total_frames,
            execution_lock=execution_lock,
        )
        self._encode_batcher.start()

        metadata = {
            **self._policy.metadata,
            "max_batch_size": self._max_batch_size,
            "max_wait_ms": self._max_wait_ms,
            "batch_buckets": self._batch_buckets,
            "encode_max_batch_size": self._encode_max_batch_size,
            "encode_max_wait_ms": self._encode_max_wait_ms,
            "encode_max_total_frames": self._encode_max_total_frames,
        }
        self._metadata = metadata
        try:
            async with _server.serve(
                self._handler,
                self._host,
                self._port,
                compression=None,
                max_size=None,
                process_request=_health_check,
            ) as server:
                await server.serve_forever()
        finally:
            await self._batcher.close()
            await self._encode_batcher.close()
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._batcher = None
            self._encode_batcher = None
            self._executor = None

    async def _handler(self, websocket: _server.ServerConnection) -> None:
        logger.info("Connection from %s opened", websocket.remote_address)
        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack(self._metadata))

        while True:
            try:
                request = msgpack_numpy.unpackb(await websocket.recv())
                response = await self._dispatch(request)
                await websocket.send(packer.pack(response))
            except websockets.ConnectionClosed:
                logger.info("Connection from %s closed", websocket.remote_address)
                return
            except Exception as error:
                request_id = None
                if isinstance(locals().get("request"), dict):
                    request_id = request.get("request_id")
                logger.exception("Protocol-v2 request failed")
                await websocket.send(
                    packer.pack(
                        {
                            "protocol_version": PROTOCOL_VERSION,
                            "request_id": request_id,
                            "error": str(error),
                            "traceback": traceback.format_exc(),
                        }
                    )
                )

    async def _dispatch(self, request: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(request, dict):
            raise ValueError("request must be a mapping")
        if request.get("protocol_version") != PROTOCOL_VERSION:
            raise ValueError("unsupported protocol_version")

        op = request.get("op")
        if op == "encode":
            return await self._encode(request)
        if op == "infer":
            self._policy.validate_infer_request(request)
            if self._batcher is None:
                raise RuntimeError("dynamic batcher is not running")
            return await self._batcher.submit(request)
        if op == "metadata":
            return dict(self._metadata)
        raise ValueError(f"unsupported operation: {op!r}")

    async def _encode(self, request: dict[str, Any]) -> dict[str, Any]:
        if request.get("model_fingerprint") not in (
            None,
            self._policy.model_fingerprint,
        ):
            raise ValueError("model_fingerprint mismatch")
        if self._encode_batcher is None:
            raise RuntimeError("encode batcher is not running")
        encoded = await self._encode_batcher.submit(request.get("images"))
        image_emb_dtype = request.get("image_emb_dtype", "float32")
        if image_emb_dtype not in ("float16", "float32"):
            raise ValueError("image_emb_dtype must be float16 or float32")
        image_emb = np.asarray(
            encoded["image_emb"], dtype=np.dtype(image_emb_dtype)
        )
        return {
            "protocol_version": PROTOCOL_VERSION,
            "request_id": request.get("request_id"),
            "image_emb": image_emb,
            "model_fingerprint": self._policy.model_fingerprint,
            **{key: value for key, value in encoded.items() if key != "image_emb"},
        }


def _health_check(
    connection: _server.ServerConnection, request: _server.Request
) -> _server.Response | None:
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    return None
