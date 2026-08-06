from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
import concurrent.futures
import dataclasses
import time
from typing import Any


@dataclasses.dataclass
class _PendingRequest:
    request: dict[str, Any]
    future: asyncio.Future
    enqueue_time: float


class DynamicBatcher:
    """Collect requests for a short window and execute one synchronous batch."""

    def __init__(
        self,
        infer_batch: Callable[..., list[dict[str, Any]]],
        executor: concurrent.futures.Executor,
        *,
        max_batch_size: int,
        max_wait_ms: float,
        max_queue_size: int,
        batch_buckets: Sequence[int],
    ) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be positive")
        if max_wait_ms < 0:
            raise ValueError("max_wait_ms must be non-negative")
        if not batch_buckets or max(batch_buckets) < max_batch_size:
            raise ValueError("batch_buckets must cover max_batch_size")

        self._infer_batch = infer_batch
        self._executor = executor
        self._max_batch_size = max_batch_size
        self._max_wait_seconds = max_wait_ms / 1000.0
        self._batch_buckets = tuple(sorted(set(batch_buckets)))
        self._queue: asyncio.Queue[_PendingRequest] = asyncio.Queue(
            maxsize=max_queue_size
        )
        self._worker: asyncio.Task | None = None

    def start(self) -> None:
        if self._worker is not None:
            raise RuntimeError("dynamic batcher already started")
        self._worker = asyncio.create_task(self._run(), name="mme-dynamic-batcher")

    async def close(self) -> None:
        if self._worker is None:
            return
        self._worker.cancel()
        try:
            await self._worker
        except asyncio.CancelledError:
            pass
        self._worker = None

    async def submit(self, request: dict[str, Any]) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        pending = _PendingRequest(
            request=request,
            future=future,
            enqueue_time=time.monotonic(),
        )
        try:
            self._queue.put_nowait(pending)
        except asyncio.QueueFull as error:
            raise RuntimeError("inference queue is full") from error
        return await future

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            first = await self._queue.get()
            batch = [first]
            deadline = loop.time() + self._max_wait_seconds

            while len(batch) < self._max_batch_size:
                timeout = deadline - loop.time()
                if timeout <= 0:
                    break
                try:
                    item = await asyncio.wait_for(self._queue.get(), timeout=timeout)
                except TimeoutError:
                    break
                batch.append(item)

            model_start = time.monotonic()
            try:
                results = await loop.run_in_executor(
                    self._executor,
                    lambda: self._infer_batch(
                        [item.request for item in batch],
                        batch_buckets=self._batch_buckets,
                    ),
                )
                if len(results) != len(batch):
                    raise RuntimeError(
                        "infer_batch returned a different number of responses"
                    )
                for item, result in zip(batch, results, strict=True):
                    result["queue_time_ms"] = (
                        model_start - item.enqueue_time
                    ) * 1000.0
                    if not item.future.cancelled():
                        item.future.set_result(result)
            except Exception as error:
                for item in batch:
                    if not item.future.cancelled():
                        item.future.set_exception(error)
            finally:
                for _ in batch:
                    self._queue.task_done()
