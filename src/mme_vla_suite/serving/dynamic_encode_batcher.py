from __future__ import annotations

import asyncio
from collections.abc import Callable
import concurrent.futures
import dataclasses
import logging
import time
from typing import Any

import numpy as np


logger = logging.getLogger(__name__)


@dataclasses.dataclass
class _PendingEncode:
    images: np.ndarray
    future: asyncio.Future
    enqueue_time: float


class DynamicEncodeBatcher:
    """Combine frame-encode requests into one vision-encoder forward."""

    def __init__(
        self,
        encode_frames: Callable[[np.ndarray], np.ndarray],
        executor: concurrent.futures.Executor,
        *,
        max_batch_size: int,
        max_wait_ms: float,
        max_total_frames: int,
        execution_lock: asyncio.Lock | None = None,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError("encode max_batch_size must be positive")
        if max_wait_ms < 0:
            raise ValueError("encode max_wait_ms must be non-negative")
        if max_total_frames < 1:
            raise ValueError("encode max_total_frames must be positive")
        self._encode_frames = encode_frames
        self._executor = executor
        self._max_batch_size = max_batch_size
        self._max_wait_seconds = max_wait_ms / 1000.0
        self._max_total_frames = max_total_frames
        self._execution_lock = execution_lock
        self._queue: asyncio.Queue[_PendingEncode] = asyncio.Queue()
        self._worker: asyncio.Task | None = None
        self._deferred: _PendingEncode | None = None

    def start(self) -> None:
        if self._worker is not None:
            raise RuntimeError("dynamic encode batcher already started")
        self._worker = asyncio.create_task(
            self._run(), name="mme-dynamic-encode-batcher"
        )

    async def close(self) -> None:
        if self._worker is None:
            return
        self._worker.cancel()
        try:
            await self._worker
        except asyncio.CancelledError:
            pass
        self._worker = None

    async def submit(self, images: Any) -> dict[str, Any]:
        images = np.asarray(images)
        if images.dtype != np.uint8:
            raise ValueError(f"encode images must be uint8, got {images.dtype}")
        if images.ndim != 5 or images.shape[1] != 1 or images.shape[-1] != 3:
            raise ValueError("encode images must have shape (T, 1, H, W, 3)")
        if not 1 <= images.shape[0] <= self._max_total_frames:
            raise ValueError(
                f"encode frame count must be in [1, {self._max_total_frames}]"
            )

        loop = asyncio.get_running_loop()
        future = loop.create_future()
        await self._queue.put(
            _PendingEncode(
                images=images,
                future=future,
                enqueue_time=time.monotonic(),
            )
        )
        return await future

    async def _next(self) -> _PendingEncode:
        if self._deferred is not None:
            item = self._deferred
            self._deferred = None
            return item
        return await self._queue.get()

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            first = await self._next()
            batch = [first]
            total_frames = first.images.shape[0]
            deadline = loop.time() + self._max_wait_seconds

            while (
                len(batch) < self._max_batch_size
                and total_frames < self._max_total_frames
            ):
                timeout = deadline - loop.time()
                if timeout <= 0:
                    break
                try:
                    item = await asyncio.wait_for(
                        self._queue.get(), timeout=timeout
                    )
                except TimeoutError:
                    break
                item_frames = item.images.shape[0]
                if total_frames + item_frames > self._max_total_frames:
                    self._deferred = item
                    break
                batch.append(item)
                total_frames += item_frames

            try:
                combined = np.concatenate([item.images for item in batch], axis=0)

                def execute_batch():
                    encode_start = time.monotonic()
                    encoded = self._encode_frames(combined)
                    encode_end = time.monotonic()
                    return encode_start, encode_end, encoded

                if self._execution_lock is None:
                    encode_start, encode_end, encoded = await loop.run_in_executor(
                        self._executor, execute_batch
                    )
                else:
                    async with self._execution_lock:
                        encode_start, encode_end, encoded = (
                            await loop.run_in_executor(
                                self._executor, execute_batch
                            )
                        )
                if encoded.shape[0] != total_frames:
                    raise RuntimeError("encode_frames returned an invalid frame count")

                offset = 0
                queue_times = []
                for item in batch:
                    frame_count = item.images.shape[0]
                    result = {
                        "image_emb": encoded[offset : offset + frame_count],
                        "queue_time_ms":
                            (encode_start - item.enqueue_time) * 1000.0,
                        "encode_time_ms":
                            (encode_end - encode_start) * 1000.0,
                        "encode_batch_size": len(batch),
                        "encode_batch_frames": total_frames,
                    }
                    queue_times.append(result["queue_time_ms"])
                    offset += frame_count
                    if not item.future.cancelled():
                        item.future.set_result(result)

                logger.info(
                    "encode batch=%d frames=%d queue_ms_mean=%.1f encode_ms=%.1f",
                    len(batch),
                    total_frames,
                    sum(queue_times) / len(queue_times),
                    (encode_end - encode_start) * 1000.0,
                )
            except Exception as error:
                for item in batch:
                    if not item.future.cancelled():
                        item.future.set_exception(error)
            finally:
                for _ in batch:
                    self._queue.task_done()
