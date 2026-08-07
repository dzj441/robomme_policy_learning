# Stateless batched RoboMME serving

This mode is an additive alternative to the legacy stateful WebSocket server.
It currently supports the `perceptual-framesamp-modul`-style configuration:
perceptual memory, frame sampling, one memory view, and 16 tokens per frame.

The client owns the complete episode history. New front-view frames are sent to
the server with protocol-v2 `encode` requests and cached locally as 4x4 image
tokens. Before inference, the client applies the legacy linspace selection and
right-pads a fixed 32-frame memory packet. The server reconstructs position and
normalized state embeddings, dynamically groups requests, and invokes
`_sample_actions` once for the entire batch.

Start a server with:

```bash
python scripts/serve_policy.py \
  --seed=7 \
  --port=8600 \
  --serving-mode=stateless-batched \
  --max-batch-size=1 \
  --max-wait-ms=0 \
  policy:checkpoint \
  --policy.config=mme_vla_suite \
  --policy.dir=/path/to/checkpoint
```

Legacy serving remains the default. A protocol-v2 client is selected in
`examples/robomme/eval.py` with `--args.serving-mode=stateless-batched`.

The multi-GPU evaluator lives in the companion eval-kit branch:

```bash
ROOT=/path/to/RoboMME \
POLICY_REPO=/path/to/robomme_policy_learning \
KIT_ROOT=/path/to/robomme-eval-kit \
CKPT=/path/to/checkpoint \
SEED=7 \
OUT=/path/to/eval_out/stateless_batched \
bash orchestration/run_8gpu_fastest.sh
```

The fastest configuration measured on the source 8-GPU machine runs one model
server and four evaluator workers per GPU (32 workers total). Although dynamic
batching remains available, the environment and history-encoding phases stagger
requests enough that `max_batch_size=1` and `max_wait_ms=0` were fastest in the
controlled full benchmark. Server logs include logical request count, physical
forward count, actual batch size, bucket size, and model latency.

See [`README_zh.md`](../README_zh.md) and the companion eval-kit README for the
architecture, exact configuration, and full 800-episode results.
