# Temporal/State Memory：实现、训练与评测交接

## 发布分支

- 训练：`experiment/temporal-state-memory`
- stateless 并行评测兼容：`experiment/temporal-state-memory-eval`
- eval-kit：`experiment/temporal-state-memory-eval`（仓库 `dzj441/robomme-eval-kit`）

Anchor/Recent 实验已从这些分支剥离。训练分支只包含 FastIO 输入管线、
Temporal/State 模块和对应 H100 launcher；评测分支是在已验证的
`codex/stateless-batched-eval` 上增加同一个模型模块。

## 模块

baseline 仍均匀采样 32 帧，每帧 16 个视觉 token，总预算保持 512。
Temporal/State 额外执行：

1. 将每帧 8 维 robot state 投影后，与图像和位置特征融合；
2. 将每帧 16 个 token 平均池化为一个 frame summary；
3. 显式计算相邻 sampled frame 的差分；
4. 在 32 个 frame summary 上运行一层 8-head、64-d/head self-attention；
5. 经过 2048 维 MLP 后，将 frame residual 广播回该帧的 16 个空间 token。

新增约 7.88M 参数（约占 3.326B 模型的 0.24%），不增加 memory token
数量、SigLIP 编码量或 action backbone 长度。

## 8×H100 训练

已有开发机补 cache 和三个仓库的分支交接统一见
[`robomme_benchmark/DEV_MACHINE_SETUP.zh-CN.md`](https://github.com/dzj441/robomme_benchmark/blob/feature/shared-h100-command-bridge/DEV_MACHINE_SETUP.zh-CN.md)。

需要准备：

- `DATASET_PATH/data` 与 `DATASET_PATH/features`；
- `ASSETS_BASE_DIR/mme_vla_suite/robomme/norm_stats.json`；
- `OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_base/params`；
- 已完成并带 `COMPLETE` 标记的 frame-sampling cache；
- 可写的 `/dev/shm`（用于 batch IPC）。

示例：

```bash
git clone --branch experiment/temporal-state-memory \
  https://github.com/dzj441/robomme_policy_learning.git RoboMME_policy
cd RoboMME_policy

TRAIN_PYTHON=/path/to/robomme-vla/bin/python \
DATASET_PATH=/data/robomme_preprocessed_data \
ASSETS_BASE_DIR=/data/training_runs/assets \
CHECKPOINT_BASE_DIR=/data/training_runs/ckpts \
OPENPI_DATA_HOME=/data/openpi_data \
ROBOMME_FRAME_SAMPLING_CACHE=/data/cache/frame_sampling_history_v1 \
bash scripts/train_8h100_temporal_state.sh --overwrite
```

launcher 会先在 `/tmp` 完成 2-step preflight，再运行 global batch 64、
8-way FSDP、seed 42、80k steps 的正式训练。W&B 强制 offline。所有路径都可
通过上述环境变量覆盖，不应把数据、checkpoint 或 token 提交到 Git。

## 并行评测

policy 和 eval-kit 建议分别 clone：

```bash
git clone --branch experiment/temporal-state-memory-eval \
  https://github.com/dzj441/robomme_policy_learning.git RoboMME_policy_eval
git clone --branch experiment/temporal-state-memory-eval \
  https://github.com/dzj441/robomme-eval-kit.git robomme-eval-kit
```

```bash
ROOT=/path/to/RoboMME \
POLICY_REPO=/path/to/RoboMME_policy_eval \
TRAIN_ROOT=/data/training_runs/ckpts/mme_vla_suite \
OUT_ROOT=/data/eval_out/temporal_state_seed7 \
PRESET=fastest NUM_GPUS=8 CLIENTS_PER_GPU=4 SEED=7 STEP=79999 \
bash robomme-eval-kit/orchestration/run_memory_explorations_seed7.sh
```

在 2×4090、2 server、8 env、seed 7 的完整 800-episode 评测中，79999
checkpoint 得到 44.5% SR，0 个评测错误；该单 seed 数值仅用于方向筛选，不能
替代 7/17/27 三 seed 报告。
