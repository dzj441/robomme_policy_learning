# MME-VLA 无状态并行评测

本文档介绍 `codex/stateless-batched-eval` 分支新增的无状态推理服务、动态 batching、RoboMME client 历史管理、legacy 数值一致模式，以及在完整 800 episodes 上的实测结果。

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

`encode` 接收 front/base view 的 `uint8[T, 1, H, W, 3]` 图片。吞吐模式由 client 按最多 128 帧切块并 pad 到固定 bucket；`legacy_exact_encode` 模式保留每次新增 frame group 的原始 `T` shape，不做 bucket padding。server 返回每帧 4×4 的 16 个 image tokens：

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

因此某个请求的 noise 不依赖同 batch 里的其他 client、请求顺序或 bucket padding。B=1 时另有一条 legacy-exact 分支：直接把该请求的 sample key 传给 `_sample_actions`，让模型内部生成 noise，保持与原 wrapper 完全相同的 JAX graph。client 只在请求成功后递增 index；失败后再次调用仍使用相同的 `inference_index`，因此不会跳过该请求对应的随机数流。`request_id` 只做响应配对，当前实现不提供 server 端去重缓存。

## Eager 与 lazy 历史编码

- `LAZY_HISTORY_ENCODE=false`（推荐）：每次积累到的新历史帧都立即 encode，最接近 legacy memory 行为；重复运行结果稳定。
- `LAZY_HISTORY_ENCODE=true`（实验选项）：只 encode 当前或未来可能被 frame sampler 选中的帧，降低编码量，但会改变 image encoder 的 batch shape 和 BF16 数值路径。

受临界成功 episode 放大影响，lazy 在本次完整测试里产生了小幅 SR 漂移，而 warm-cache 总耗时没有优于 eager。因此默认推荐 eager。

严格 parity 还需要 `legacy_exact_encode=true`。普通 eager 模式会把视觉编码 pad 到固定 frame bucket，以减少 JIT shape 数量；这会改变 BF16 的数值路径。exact 模式不做 padding，并要求 encode batch size 为 1，从而复现 legacy `MemoryBuffer.add_buffer()` 的调用形状。

## 四种 8-GPU 运行方案

以下结果统一使用 seed 7、checkpoint 79999、16 tasks × 50 episodes，共 800 episodes。完整 launcher 位于配套 [robomme-eval-kit](https://github.com/dzj441/robomme-eval-kit/tree/codex/stateless-batched-eval)。

| 方案 | Server / Env | 关键数值路径 | 时间 | Success / SR | 用途 |
|---|---:|---|---:|---:|---|
| 原始 legacy | 16 / 16 | stateful、默认 XLA autotune、各 server 独立首次编译 | 平均 1413 s | 370–371 / 46.25–46.375% | 原始基线 |
| 历史最快 680 秒 | 8 / 32 | stateless、B=1 显式 noise、bucket encode、warm cache | 680 s | 362 / 45.25% | 历史最快，parity 修复前 |
| 当前最快约 710 秒 | 8 / 32 | legacy B=1 RNG graph、bucket encode、autotune + 隔离预热 | 716 s | 366 / 45.75% | 当前推荐吞吐配置 |
| deterministic exact | 8 / 32 | legacy B=1 RNG graph、exact encode、autotune=0、隔离预热 | 894 / 912 s | 两次均为 370 / 46.25% | 正式、跨空 cache 可复现 |

### 1. 原始 legacy

```text
8 GPUs
2 stateful servers / GPU = 16 servers
1 env / server = 16 envs
global_round_robin_v1
B=1
history 和 RNG 保存在 server
保存视频
默认 XLA autotune，无统一预热
```

三轮耗时为 1405、1423、1411 秒，成功数为 371、370、370。总 SR 接近，但 episode outcome 两两有 55、65、64 个 flip。

### 2. 历史最快 680 秒

```text
8 GPUs
1 stateless server / GPU = 8 servers
4 envs / GPU = 32 envs
B=1 / wait=0
balanced_steal_v1
eager history encode
LAZY_HISTORY_ENCODE=false
bucket encode
视频关闭，float32 transport，per-GPU NUMA affinity
warm JAX cache
```

该历史版本在 B=1 时仍显式生成 per-request noise，然后调用 batched `_sample_actions`。数学语义与 legacy 相同，但 JAX graph 和 BF16 数值路径不同。结果为 680 秒、362/800（45.25%）。这是所有实验中 wall time 最小的一轮，但属于 parity 修复前实现，不是当前 HEAD 的正式入口。

### 3. 当前最快 716 秒

当前 [`run_8gpu_fastest.sh`](https://github.com/dzj441/robomme-eval-kit/blob/codex/stateless-batched-eval/orchestration/run_8gpu_fastest.sh) 保留 680 秒版本的 8 servers / 32 envs、B=1、balanced-steal、eager bucket encode、视频关闭和 NUMA 配置，但将 B=1 改为直接传入 legacy sample key，由 `_sample_actions` 内部生成 noise，并增加隔离预热和 cache marker。

```text
LAZY_HISTORY_ENCODE=false
LEGACY_EXACT_ENCODE=false
MAX_BATCH_SIZE=1
MAX_WAIT_MS=0
XLA autotune=开启
```

结果为 716 秒、366/800（45.75%）。相对历史 680 秒版本慢 36 秒（约 5.3%），增加 4 个 success，SR 提升 0.50 个百分点。两种数值路径产生了不同的轨迹和 episode 长度，因此 36 秒不能全部解释成模型 forward 开销。

### 4. Deterministic exact

正式方案使用 [`run_8gpu_deterministic_parity.sh`](https://github.com/dzj441/robomme-eval-kit/blob/codex/stateless-batched-eval/orchestration/run_8gpu_deterministic_parity.sh)：

```text
8 servers / 32 envs
B=1 / wait=0
balanced_steal_v1
LAZY_HISTORY_ENCODE=false
LEGACY_EXACT_ENCODE=true
encode batch / wait = 1 / 0
ENCODE_MAX_TOTAL_FRAMES=4096
SERVER_XLA_FLAGS=--xla_gpu_autotune_level=0
独立 autotune0 cache + 隔离预热
```

两个完全独立的空 cache 分别运行 912 秒和 894 秒，均为 370/800（46.25%），且 800 个 episode outcome 完全一致、0 flips。相对 legacy 平均 1413 秒，平均 wall time 降低约 36%，吞吐提升约 1.56×。

四种方案中，三个 stateless 方案均设置 `LAZY_HISTORY_ENCODE=false`。lazy 实验为 681 秒、357/800（44.625%），没有更快且 SR 更低，因此不推荐。

## legacy episode flip 与确定性预热

三次旧 legacy 完整运行的总 SR 都在 46.25% 左右，但两两分别有 55、65、64 个 episode 翻转，共 92 个 episode 至少翻转一次。为找到首分叉点，新增了两层 opt-in trace：

- evaluator JSONL：episode seed、pretrajectory、图像 hash、state、buffer、infer 输入输出，以及每一步 action/observation；
- policy NPZ：`image_emb_4x4`、变换后的 observation、`(1,512,...)` memory、prompt mask、sample RNG 和 raw `(1,20,32)` 模型输出。

对 `BinFill episode 5` 同时运行 16 个独立 legacy server，结果为 12 success / 4 failure。所有模型输入和 RNG 均逐位一致，第一次 raw action 已不同，最大差为 `0.0048828125`。每个 server 使用独立空 cache 并发首次编译时可以稳定复现差异；先由一个隔离进程填充 shared JAX persistent cache 后，不同 server 拓扑下的完整 1103 个 rollout event 全部一致。

进一步把两个 single-server 进程固定在同一 GPU 上串行运行、各用一个独立空 cache，首个 infer 的输入仍全部逐位一致，但 raw action 有 394/640 个值不同，最大差 `0.001953125`。所以 fresh GPU autotune 本身就足以产生不同数值 executable，并发不是必要条件。

设置 `--xla_gpu_autotune_level=0` 后，四个独立空 cache 的完整 1311-event rollout 全部一致；其中两次额外设置 deterministic ops，结果仍相同，说明只关闭 autotune 已足够。两个独立空 cache 的完整 800-episode stateless-exact 运行也都得到 370/800，并且 episode outcome 800/800 一致。flip 因此不是 simulator seed、client history、RNG 或 steady-state server 并发状态造成的。

`serve_policy.py --prewarm-only` 会用固定 synthetic request 编译所需 batch graph；配套 launcher 在启动八个 server 前串行执行它并写入带 driver、checkpoint、代码、JAX 版本和 XLA flags 摘要的 cache marker。strict preset 同时关闭 autotune，从而在 cache 被删除后仍可生成一致 executable。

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

examples/robomme/compare_episode_traces.py
    比较多个 JSONL rollout trace 并报告第一个分叉字段
```

## 启动单个 server

```bash
XLA_FLAGS=--xla_gpu_autotune_level=0 \
python scripts/serve_policy.py \
  --seed=7 \
  --port=8600 \
  --serving-mode=stateless-batched \
  --max-batch-size=1 \
  --max-wait-ms=0 \
  --encode-max-batch-size=1 \
  --encode-max-wait-ms=0 \
  --legacy-exact-encode \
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
| deterministic exact 0 | 8 / 32，独立空 cache，autotune=0 | 关闭 | 912 s | 370/800 | 46.250% | 0 |
| deterministic exact 1 | 8 / 32，第二个独立空 cache | 关闭 | 894 s | 370/800 | 46.250% | 0 |
| pinned-cache legacy | 16 / 16，固定另一份 autotuned cache | 保存 | 987 s | 363/800 | 45.375% | 0 |
| pinned-cache stateless exact | 8 / 32，复用上行 cache | 关闭 | 915 s | 363/800 | 45.375% | 0 |
| pinned-cache stateless exact，16 env | 8 / 16 | 关闭 | 974 s | 363/800 | 45.375% | 0 |
| stateless throughput，bucket encode | 8 / 32 | 关闭 | **716 s** | 366/800 | 45.750% | 0 |
| 较早的 stateless eager，parity 修复前 | 8 / 32 | 关闭 | 680 s | 362/800 | 45.250% | 0 |
| stateless lazy，warm cache | 8 / 32 | 关闭 | 681 s | 357/800 | 44.625% | 0 |

两个 autotune-disabled 空-cache 完整运行均为 370/800，episode outcome 在 800/800 上完全一致，因此 strict baseline 是可重复的 46.25%。固定另一份 autotuned cache 时，legacy、32-env stateless exact 和 16-env stateless exact 均为 363/800 且同样 800/800 一致，这证明 wrapper parity，也说明“只共享 cache”会固定一次选择，却不能定义跨空-cache基准。吞吐 preset 的 716 秒结果使用 bucket encode，不承诺逐位 parity，但仍在此前完整运行的合理 SR 范围内。

这些时间只代表测试机器；首次运行必须区分 cold run 和 persistent compilation cache 已预热的 warm run。正式数值对照使用 eval-kit 的 `orchestration/run_8gpu_deterministic_parity.sh`，只追求最大吞吐时使用 `orchestration/run_8gpu_fastest.sh`。

## 限制

- 第一版只覆盖单 checkpoint、单 GPU server、多 client；多 GPU 由外部 launcher 映射。
- 尚未实现跨 GPU router、embedding 压缩、共享内存或多 checkpoint 混合 batching。
- 当前固定 memory schema 与 `perceptual-framesamp-modul` 对齐；换模型前需要重新核对 token 数、embedding 维度和 history config。
- `video_mode=off` 是吞吐配置；如果需要评测视频，应预期额外 I/O 和编码开销。
- persistent cache marker 覆盖同一 driver、checkpoint、代码、JAX、batch 和 XLA flags；任一项变化后都应重新预热并重跑 parity。
- 关闭 autotune 后本机 steady infer 约从 59–60 ms 增至 81 ms；两个 strict 端到端 cold-cache 完整运行仍为 894–912 秒。
