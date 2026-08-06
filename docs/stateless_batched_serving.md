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
  --max-batch-size=2 \
  --max-wait-ms=100 \
  policy:checkpoint \
  --policy.config=mme_vla_suite \
  --policy.dir=/path/to/checkpoint
```

Legacy serving remains the default. A protocol-v2 client is selected in
`examples/robomme/eval.py` with `--args.serving-mode=stateless-batched`.

The multi-GPU evaluator lives in the companion eval-kit branch:

```bash
NVIDIA_DRIVER_VERSION=550.163.01 \
SEED=7 \
OUT=/path/to/eval_out/stateless_batched \
bash orchestration/run_8gpu_stateless_batched.sh
```

That launcher runs one model server per GPU and maps two of the 16 evaluation
shards to each server. Server logs include logical request count, physical
forward count, actual batch size, bucket size, and model latency.
