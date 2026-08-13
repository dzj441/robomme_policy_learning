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

### 新集群从公开 ModelScope 包恢复

训练代码相对上游不是只有配置修改：当前分支新增了连续 frame-history
memmap cache、worker 到训练主进程的共享内存 batch IPC、真正的 80k 入口和
Temporal/State 参数树。因此只恢复原始 `data/features` 还不够。

公开包 `dzjjzd/robomme-minimal-train-bundle` 现在分为两部分：根目录是原始
压缩训练数据、π0.5 base 和 norm stats；约 47 GiB 的
`accelerated_training/` 是 frame cache 和 4 MiB 离线 tokenizer。新机器本地
解压旧包即可，不上传约 638 GiB 的解压副本。独立 SigLIP encoder、已训练的
79999 checkpoint、失败的约 932 GiB current-image SigLIP cache、Anchor/Recent、
日志和中间 checkpoint 都不是从 π0.5 base 开始训练的依赖，因此不在补充包中。

```bash
git clone --branch experiment/temporal-state-memory \
  https://github.com/dzj441/robomme_policy_learning.git RoboMME_policy
cd RoboMME_policy

# 仓库为公开下载；脚本会自行 unset notebook 的 HTTP(S)/ALL proxy。
INSTALL_ROOT=/data/robomme_training \
POLICY_REPO="$PWD" \
bash scripts/setup_new_cluster_from_modelscope.sh
```

若已有旧版 343 GiB bundle 和解压数据，只补新增资产：

```bash
INSTALL_ROOT=/data/robomme_training \
BUNDLE_DIR=/data/robomme-minimal-train-bundle \
DATASET_PATH=/data/robomme_preprocessed_data \
MODE=accelerated-only EXTRACT_DATA=0 \
bash scripts/setup_new_cluster_from_modelscope.sh
```

大 memmap 在 ModelScope 中拆成 12 个传输块以支持并发、断点下载。脚本先用
`accelerated_training/frame_sampling_history_v1/SHA256SUMS` 校验，再按字典序无损拼回
`image_emb_4x4.bf16` 并检查精确字节数，同时把 cache metadata 的
`source_dataset` 改为新机器实际路径。可设置
`REMOVE_TRANSPORT_PARTS=1`，在重建后删除 48 GiB transport parts。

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
