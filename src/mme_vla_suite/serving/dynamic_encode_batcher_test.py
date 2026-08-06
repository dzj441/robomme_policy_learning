import asyncio
import concurrent.futures

import numpy as np

from mme_vla_suite.serving.dynamic_encode_batcher import DynamicEncodeBatcher


def test_combines_and_splits_encode_requests():
    async def run_test():
        calls = []

        def encode_frames(images):
            calls.append(images.copy())
            values = images[:, 0, 0, 0, 0].astype(np.float32)
            return values[:, None, None]

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            batcher = DynamicEncodeBatcher(
                encode_frames,
                executor,
                max_batch_size=4,
                max_wait_ms=20,
                max_total_frames=128,
            )
            batcher.start()
            requests = [
                np.full((16, 1, 2, 2, 3), value, dtype=np.uint8)
                for value in range(4)
            ]
            results = await asyncio.gather(
                *(batcher.submit(request) for request in requests)
            )
            await batcher.close()

        assert len(calls) == 1
        assert calls[0].shape[0] == 64
        for value, result in enumerate(results):
            assert result["encode_batch_size"] == 4
            assert result["encode_batch_frames"] == 64
            np.testing.assert_array_equal(
                result["image_emb"],
                np.full((16, 1, 1), value, dtype=np.float32),
            )

    asyncio.run(run_test())
