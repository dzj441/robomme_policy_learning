import asyncio
import concurrent.futures

from mme_vla_suite.serving.dynamic_batcher import DynamicBatcher


def test_zero_wait_batches_requests_that_are_already_queued() -> None:
    async def scenario() -> None:
        calls = []

        def infer_batch(requests, *, batch_buckets):
            calls.append((list(requests), tuple(batch_buckets)))
            return [{"value": request["value"]} for request in requests]

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            batcher = DynamicBatcher(
                infer_batch,
                executor,
                max_batch_size=4,
                max_wait_ms=0,
                max_queue_size=16,
                batch_buckets=(1, 2, 4),
            )
            pending = [
                asyncio.create_task(batcher.submit({"value": value}))
                for value in range(4)
            ]
            await asyncio.sleep(0)
            batcher.start()
            results = await asyncio.gather(*pending)
            await batcher.close()

        assert [result["value"] for result in results] == list(range(4))
        assert len(calls) == 1
        assert len(calls[0][0]) == 4

    asyncio.run(scenario())


def test_zero_wait_batches_requests_queued_behind_execution_lane() -> None:
    async def scenario() -> None:
        calls = []
        execution_lock = asyncio.Lock()

        def infer_batch(requests, *, batch_buckets):
            calls.append(list(requests))
            return [{"value": request["value"]} for request in requests]

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            batcher = DynamicBatcher(
                infer_batch,
                executor,
                max_batch_size=4,
                max_wait_ms=0,
                max_queue_size=16,
                batch_buckets=(1, 2, 4),
                execution_lock=execution_lock,
            )
            await execution_lock.acquire()
            batcher.start()
            pending = [
                asyncio.create_task(batcher.submit({"value": value}))
                for value in range(4)
            ]
            await asyncio.sleep(0)
            execution_lock.release()
            results = await asyncio.gather(*pending)
            await batcher.close()

        assert [result["value"] for result in results] == list(range(4))
        assert len(calls) == 1
        assert len(calls[0]) == 4

    asyncio.run(scenario())
