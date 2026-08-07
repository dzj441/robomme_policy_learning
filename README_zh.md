# MME-VLA 无状态并行评测

本文档介绍 `codex/stateless-batched-eval` 分支新增的无状态推理服务、动态 batching、RoboMME client 历史管理，以及在完整 800 episodes 上的实测结果。

这是一条增量实现路径：legacy stateful server 完整保留，通过 `--serving-mode` 选择；当前无状态实现主要面向 `perceptual-framesamp-modul`（frame sampling、单 memory view、每帧 16 个 token）。多 GPU 调度脚本位于配套仓库 [dzj441/robomme-eval-kit](https://github.com/dzj441/robomme-eval-kit/tree/codex/stateless-batched-eval)。

## 为什么需要无状态 server

legacy `MME_VLA_Policy` 在 server 内保存单个 episode 的可变状态：

```text
mem_buffer
step_idx
exec_start_idx
_rng
```

因此，同一个 policy 实例不能安全地同时服务多个环境；如果多个 client 交错调用 `reset / add_buffer / infer`，历史和随机数流会互相影响。legacy wrapper 还把输入强制扩成 `B=1`，循环调用它只会产生多次 forward，并不是真正的 batch inference。

新路径把 episode 状态全部搬到 client，server 只保留模型参数、JIT executable、只读 metadata 和排队器：

```text
多个 RoboMME env
      │
      ├── client 保存 image embedding / state / step / inference_index
      ├── client 选取并补齐固定 32 帧 memory packet
      │
      ▼
无状态 WebSocket server
      ├── encode：批量提取历史帧的 4×4 tokens
      └── infer：收集请求 → stack B 维 → 一次 _sample_actions
```

断开 server 后，只要 checkpoint fingerprint 相同，client 持有的历史仍可继续使用；`request_id` 仅负责请求与响应配对，不用来查询 server 端 session。

## Protocol v2 与 memory packet

`encode` 接收 front/base view 的 `uint8[T, 1, H, W, 3]` 图片。长序列由 client 按最多 128 帧切块，server 返回每帧 4×4 的 16 个 image tokens：

```text
image_emb: float32[T, 1, 16, 2048]
```

`infer` 前，client 严格复用 legacy frame-sampling 规则：

```python
if T < 32:
    selected = np.arange(T, dtype=np.int32)
else:
    selected = np.linspace(0, T - 1, 32, dtype=np.int32)
```

有效帧放在左侧，右侧 padding，得到固定形状：

```text
image_emb      [32, 1, 16, 2048]
state          [32, 8]
frame_indices  [32]
frame_mask     [32]
```

server 根据 `frame_indices` 重建 `PosEmb3D`，将 state 和 mask 按每帧 16 tokens 重复，再得到模型所需的：

```text
static_image_emb  [B, 512, 2048]
static_pos_emb    [B, 512, 768]
static_state_emb  [B, 512, 8]
static_mask       [B, 512]
```

state normalization 仍在 server 端使用 checkpoint norm stats 完成。请求会校验 protocol version、model fingerprint、shape、dtype、mask、frame index 和 NaN/Inf。

## 真正的 batched inference

每个请求先独立执行 input transform，随后沿 batch 维 stack，构造真实 `B` 维的 `HistAugObservation`，最后只调用一次 `_sample_actions`。输出拆分后再分别执行 output transform。

动态排队器支持：

- `max_batch_size`：最多合并多少个 infer 请求；
- `max_wait_ms`：第一个请求到达后最多等待多久；
- `batch_buckets`：按固定 bucket padding，避免 JAX 为每个 batch shape 反复编译；
- 独立的 encode batching；
- 有界队列和单请求错误隔离；
- 单 GPU execution lane，避免 encode 和 infer 在多个线程同时操作同一个 JAX 模型。

模型能力支持 batch 并不代表较大的 batch 在端到端评测中一定更快。RoboMME 的环境步进、episode 长度和历史 encode 会让请求天然错峰；在当前 8-GPU 机器的完整评测中，等待合批带来的延迟高于一次 forward 节省，因此最终最优配置是 `max_batch_size=1, max_wait_ms=0`。动态 batching 代码仍保留，适合请求更同步或 client 更多的部署。

## 与 batch 组成无关的 RNG

server 不再维护跨请求 `_rng`。client 为每个 episode 保存 `inference_index = 0, 1, ...`，server 由只读 model seed 和该 index 生成请求独立的 sample key，并显式构造：

```text
noise [B, action_horizon, action_dim]
```

因此某个请求的 noise 不依赖同 batch 里的其他 client、请求顺序或 bucket padding。client 只在请求成功后递增 index；失败后再次调用仍使用相同的 `inference_index`，因此不会跳过该请求对应的随机数流。`request_id` 只做响应配对，当前实现不提供 server 端去重缓存。

## Eager 与 lazy 历史编码

- `LAZY_HISTORY_ENCODE=false`（推荐）：每次积累到的新历史帧都立即 encode，最接近 legacy memory 行为；重复运行结果稳定。
- `LAZY_HISTORY_ENCODE=true`（实验选项）：只 encode 当前或未来可能被 frame sampler 选中的帧，降低编码量，但会改变 image encoder 的 batch shape 和 BF16 数值路径。

受临界成功 episode 放大影响，lazy 在本次完整测试里产生了小幅 SR 漂移，而 warm-cache 总耗时没有优于 eager。因此默认推荐 eager。

## 主要代码

```text
src/mme_vla_suite/policies/stateless_policy.py
    无状态 encode、请求校验、memory 重建、batched forward、per-request RNG

src/mme_vla_suite/serving/dynamic_batcher.py
src/mme_vla_suite/serving/dynamic_encode_batcher.py
    infer / encode 的 queue、deadline、bucket 和 future 分发

src/mme_vla_suite/serving/stateless_batched_websocket_server.py
    protocol-v2 WebSocket server、metadata 与执行串行化

packages/openpi-client/src/openpi_client/stateless_mme_client_policy.py
    client 端完整历史、linspace selection、right padding、重试语义

scripts/serve_policy.py
examples/robomme/eval.py
    legacy / stateless-batched 模式选择及评测接入
```

## 启动单个 server

```bash
python scripts/serve_policy.py \
  --seed=7 \
  --port=8600 \
  --serving-mode=stateless-batched \
  --max-batch-size=1 \
  --max-wait-ms=0 \
  --encode-max-batch-size=1 \
  --encode-max-wait-ms=0 \
  policy:checkpoint \
  --policy.config=mme_vla_suite \
  --policy.dir=/path/to/checkpoint
```

legacy 仍是默认模式，也可显式指定：

```bash
python scripts/serve_policy.py --serving-mode=legacy ...
```

完整 8-GPU 启动方式见配套 eval-kit 的 [`README_zh.md`](https://github.com/dzj441/robomme-eval-kit/blob/codex/stateless-batched-eval/README_zh.md)。

## 测试与完整评测结果

单元测试覆盖 client memory packet、动态 infer batcher 和动态 encode batcher：

```bash
PYTHONPATH=src:packages/openpi-client/src pytest -q \
  packages/openpi-client/src/openpi_client/stateless_mme_client_policy_test.py \
  src/mme_vla_suite/serving/dynamic_batcher_test.py \
  src/mme_vla_suite/serving/dynamic_encode_batcher_test.py
```

当前测试结果为 `14 passed`。完整评测统一使用 seed 7、checkpoint 79999、16 tasks × 50 episodes = 800 episodes：

| 方案 | server / env worker | 视频 | wall time | success | SR | errors |
|---|---:|---:|---:|---:|---:|---:|
| legacy run 0 | 16 / 16 | 保存 | 1405 s | 371/800 | 46.375% | 0 |
| legacy run 1 | 16 / 16 | 保存 | 1423 s | 370/800 | 46.250% | 0 |
| legacy run 2 | 16 / 16 | 保存 | 1411 s | 370/800 | 46.250% | 0 |
| stateless eager，cold/new compile | 8 / 32 | 关闭 | 972 s | 362/800 | 45.250% | 0 |
| stateless eager，warm cache | 8 / 32 | 关闭 | **680 s** | 362/800 | 45.250% | 0 |
| stateless lazy，warm cache | 8 / 32 | 关闭 | 681 s | 357/800 | 44.625% | 0 |

以三次 legacy 的平均 1413 秒为参照，warm stateless eager 的 wall time 减少约 51.9%，端到端吞吐约为 2.08×。两次 eager 的 800 个 episode 结果逐项完全一致；三次 legacy 的总 SR 很稳定，但 episode 层面仍有 55–65 个 success/failure 翻转，所以不能把单次 legacy 的每个 episode 当成严格 deterministic oracle。

这些时间只代表测试机器；首次运行可能触发 JAX 编译，必须区分 cold run 和 persistent compilation cache 已预热的 warm run。最终推荐的可复现实测配置由 eval-kit 的 `orchestration/run_8gpu_fastest.sh` 固化。

## 限制

- 第一版只覆盖单 checkpoint、单 GPU server、多 client；多 GPU 由外部 launcher 映射。
- 尚未实现跨 GPU router、embedding 压缩、共享内存或多 checkpoint 混合 batching。
- 当前固定 memory schema 与 `perceptual-framesamp-modul` 对齐；换模型前需要重新核对 token 数、embedding 维度和 history config。
- `video_mode=off` 是吞吐配置；如果需要评测视频，应预期额外 I/O 和编码开销。
