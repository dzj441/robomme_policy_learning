from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
import logging
import multiprocessing
import os
import tempfile
import typing
from typing import Literal, Protocol, SupportsIndex, TypeVar
import time

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import torch

import openpi.models.model as _model
import openpi.training.config as _config
from openpi.training.droid_rlds_dataset import DroidRldsDataset
import openpi.transforms as _transforms
import time

T_co = TypeVar("T_co", covariant=True)


class Dataset(Protocol[T_co]):
    """Interface for a dataset with random access."""

    def __getitem__(self, index: SupportsIndex) -> T_co:
        raise NotImplementedError("Subclasses of Dataset should implement __getitem__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class IterableDataset(Protocol[T_co]):
    """Interface for an iterable dataset."""

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of IterableDataset should implement __iter__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class DataLoader(Protocol[T_co]):
    """Interface for a data loader."""

    def data_config(self) -> _config.DataConfig:
        """Get the data config for this data loader."""
        raise NotImplementedError("Subclasses of DataLoader should implement data_config.")

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of DataLoader should implement __iter__.")


class TransformedDataset(Dataset[T_co]):
    def __init__(self, dataset: Dataset, transforms: Sequence[_transforms.DataTransformFn]):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)

    def __getitem__(self, index: SupportsIndex) -> T_co:
        return self._transform(self._dataset[index])

    def __len__(self) -> int:
        return len(self._dataset)


class IterableTransformedDataset(IterableDataset[T_co]):
    def __init__(
        self,
        dataset: IterableDataset,
        transforms: Sequence[_transforms.DataTransformFn],
        *,
        is_batched: bool = False,
    ):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)
        self._is_batched = is_batched

    def __iter__(self):
        for sample in self._dataset:
            if self._is_batched:
                # Transforms are designed to be applied to individual samples. So we need to split the batch into
                # individual samples and apply the transform to each sample individually.
                batch_size = next(v.shape[0] for v in sample.values())

                # Split batch into individual samples using tree_map
                individual_samples = [jax.tree.map(lambda x: x[i], sample) for i in range(batch_size)]  # noqa: B023

                # Transform each sample
                transformed = [self._transform(s) for s in individual_samples]

                # Recombine batch with tree_map
                yield jax.tree.map(lambda *x: np.stack(x, axis=0), *transformed)
            else:
                yield self._transform(sample)

    def __len__(self) -> int:
        return len(self._dataset)


class FakeDataset(Dataset):
    def __init__(self, model_config: _model.BaseModelConfig, num_samples: int):
        self._num_samples = num_samples
        self._observation_spec, self._action_spec = model_config.inputs_spec()

    def __getitem__(self, index: SupportsIndex) -> dict:
        rng = jax.random.key(index.__index__())

        def make_from_spec(spec: jax.ShapeDtypeStruct):
            nonlocal rng
            rng, data_rng = jax.random.split(rng)
            # Remove the batch dimension.
            shape = spec.shape[1:]
            if spec.dtype == jnp.float32:
                return jax.random.uniform(data_rng, shape=shape, minval=-1.0, maxval=1.0)
            if spec.dtype == jnp.int32:
                return jax.random.randint(data_rng, shape=shape, minval=0, maxval=2048)
            return jnp.zeros(shape=shape, dtype=spec.dtype)

        observation = jax.tree.map(make_from_spec, self._observation_spec)
        action = jax.tree.map(make_from_spec, self._action_spec)

        return {
            **observation.to_dict(),
            "actions": action,
        }

    def __len__(self) -> int:
        return self._num_samples


def create_torch_dataset(
    data_config: _config.DataConfig, action_horizon: int, model_config: _model.BaseModelConfig
) -> Dataset:
    """Create a dataset for training."""
    repo_id = data_config.repo_id
    if repo_id is None:
        raise ValueError("Repo ID is not set. Cannot create dataset.")
    if repo_id == "fake":
        return FakeDataset(model_config, num_samples=1024)
    
    import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
    
    dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(repo_id)
    dataset = lerobot_dataset.LeRobotDataset(
        data_config.repo_id,
        delta_timestamps={
            key: [t / dataset_meta.fps for t in range(action_horizon)] for key in data_config.action_sequence_keys
        },
    )

    if data_config.prompt_from_task:
        dataset = TransformedDataset(dataset, [_transforms.PromptFromLeRobotTask(dataset_meta.tasks)])

    return dataset


def create_rlds_dataset(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    shuffle: bool = False,
) -> Dataset:
    # At the moment, we only support DROID for RLDS datasets.
    return DroidRldsDataset(
        data_dir=data_config.rlds_data_dir,
        batch_size=batch_size,
        shuffle=shuffle,
        action_chunk_size=action_horizon,
        action_space=data_config.action_space,
        filter_dict_path=data_config.filter_dict_path,
    )


def transform_dataset(dataset: Dataset, data_config: _config.DataConfig, *, skip_norm_stats: bool = False) -> Dataset:
    """Transform the dataset by applying the data transforms."""
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    return TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
    )


def transform_iterable_dataset(
    dataset: IterableDataset,
    data_config: _config.DataConfig,
    *,
    skip_norm_stats: bool = False,
    is_batched: bool = False,
) -> IterableDataset:
    """Transform the dataset by applying the data transforms."""
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    return IterableTransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        is_batched=is_batched,
    )


def create_data_loader(
    config: _config.TrainConfig,
    *,
    sharding: jax.sharding.Sharding | None = None,
    shuffle: bool = False,
    num_batches: int | None = None,
    skip_norm_stats: bool = False,
    framework: Literal["jax", "pytorch"] = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create a data loader for training.

    Args:
        config: The training configuration.
        sharding: The sharding to use for the data loader (JAX only).
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return.
        skip_norm_stats: Whether to skip data normalization.
        framework: The framework to use ("jax" or "pytorch").
    """
    data_config = config.data.create(config.assets_dirs, config.model)
    logging.info(f"data_config: {data_config}")

    if data_config.rlds_data_dir is not None:
        return create_rlds_data_loader(
            data_config,
            action_horizon=config.model.action_horizon,
            batch_size=config.batch_size,
            sharding=sharding,
            shuffle=shuffle,
            num_batches=num_batches,
            skip_norm_stats=skip_norm_stats,
            framework=framework,
        )
    return create_torch_data_loader(
        data_config,
        model_config=config.model,
        action_horizon=config.model.action_horizon,
        batch_size=config.batch_size,
        sharding=sharding,
        shuffle=shuffle,
        num_batches=num_batches,
        num_workers=config.num_workers,
        seed=config.seed,
        skip_norm_stats=skip_norm_stats,
        framework=framework,
    )


def create_torch_data_loader(
    data_config: _config.DataConfig,
    model_config: _model.BaseModelConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    num_workers: int = 0,
    seed: int = 0,
    framework: str = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create a data loader for training.

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return. If the number exceeds the
            number of batches in the dataset, the data loader will loop over the dataset.
            If not provided, will iterate over the dataset indefinitely.
        num_workers: The number of worker processes to use. If zero, the data loader will
            execute in the main process.
        seed: The seed to use for shuffling the data.
    """
    dataset = create_torch_dataset(data_config, action_horizon, model_config)
    dataset = transform_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats)

    # Use TorchDataLoader for both frameworks
    # For PyTorch DDP, create DistributedSampler and divide batch size by world size
    # For JAX, divide by process count
    sampler = None
    if framework == "pytorch":
        if torch.distributed.is_initialized():
            sampler = torch.utils.data.distributed.DistributedSampler(
                dataset,
                num_replicas=torch.distributed.get_world_size(),
                rank=torch.distributed.get_rank(),
                shuffle=shuffle,
                drop_last=True,
            )
            local_batch_size = batch_size // torch.distributed.get_world_size()
        else:
            local_batch_size = batch_size
    else:
        local_batch_size = batch_size // jax.process_count()

    logging.info(f"local_batch_size: {local_batch_size}")
    data_loader = TorchDataLoader(
        dataset,
        local_batch_size=local_batch_size,
        sharding=None if framework == "pytorch" else sharding,
        shuffle=(sampler is None and shuffle),  # Don't shuffle if using sampler
        sampler=sampler,
        num_batches=num_batches,
        num_workers=num_workers,
        seed=seed,
        framework=framework,
    )

    return DataLoaderImpl(data_config, data_loader)


def create_rlds_data_loader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    framework: str = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create an RLDS data loader for training.

    Note: This data loader requires some extra dependencies -- see examples/droid/README_train.md

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return. If the number exceeds the
            number of batches in the dataset, the data loader will loop over the dataset.
            If not provided, will iterate over the dataset indefinitely.
    """
    if framework == "pytorch":
        raise NotImplementedError("PyTorch RLDS data loader is not supported yet")
    dataset = create_rlds_dataset(data_config, action_horizon, batch_size, shuffle=shuffle)
    dataset = transform_iterable_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats, is_batched=True)

    data_loader = RLDSDataLoader(
        dataset,
        sharding=sharding,
        num_batches=num_batches,
    )

    return DataLoaderImpl(data_config, data_loader)


class TorchDataLoader:
    """Torch data loader implementation."""

    def __init__(
        self,
        dataset,
        local_batch_size: int,
        *,
        sharding: jax.sharding.Sharding | None = None,
        shuffle: bool = False,
        sampler: torch.utils.data.Sampler | None = None,
        num_batches: int | None = None,
        num_workers: int = 0,
        seed: int = 0,
        framework: str = "jax",
    ):
        """Create a PyTorch data loader.

        Args:
            dataset: The dataset to load.
            local_batch_size: The local batch size for each process.
            sharding: The sharding to use for the data loader.
            shuffle: Whether to shuffle the data.
            num_batches: If provided, determines the number of returned batches. If the
                number is larger than the number of batches in the dataset, the data loader
                will loop over the dataset. If not provided, will iterate over the dataset
                indefinitely.
            num_workers: The number of worker processes to use. If zero, the data loader will
                execute in the main process.
            seed: The seed to use for shuffling the data.
        """
        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if len(dataset) < local_batch_size:
            raise ValueError(f"Local batch size ({local_batch_size}) is larger than the dataset size ({len(dataset)}).")

        # Store sharding - None for PyTorch, JAX sharding for JAX
        self._sharding = sharding
        if sharding is None and framework == "jax":
            # Use data parallel sharding by default for JAX only.
            self._sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )
        self._num_batches = num_batches
        self._active_data_iter = None
        self._closed = False
        self._thread_data_loader = os.environ.get("ROBOMME_THREAD_DATA_LOADER", "0").lower() in {
            "1",
            "true",
            "yes",
        }
        self._shared_memory_batches = os.environ.get("ROBOMME_SHARED_MEMORY_BATCHES", "0").lower() in {
            "1",
            "true",
            "yes",
        }
        if self._shared_memory_batches and framework != "jax":
            raise ValueError("ROBOMME_SHARED_MEMORY_BATCHES is only supported by the JAX data path")
        if self._thread_data_loader and self._shared_memory_batches:
            raise ValueError("ROBOMME_THREAD_DATA_LOADER and ROBOMME_SHARED_MEMORY_BATCHES are mutually exclusive")

        self._batch_shm_tempdir = None
        if self._shared_memory_batches:
            shared_root = os.environ.get("ROBOMME_BATCH_SHM_ROOT", "/dev/shm")
            self._batch_shm_tempdir = tempfile.TemporaryDirectory(
                prefix=f"robomme-batches-{os.getpid()}-",
                dir=shared_root,
            )
            os.environ["ROBOMME_BATCH_SHM_DIR"] = self._batch_shm_tempdir.name

        sharing_strategy = os.environ.get("ROBOMME_TORCH_SHARING_STRATEGY")
        if sharing_strategy:
            torch.multiprocessing.set_sharing_strategy(sharing_strategy)

        mp_context = None
        if num_workers > 0:
            mp_context = multiprocessing.get_context("spawn")

        prefetch_factor = None
        if num_workers > 0:
            prefetch_factor = int(os.environ.get("ROBOMME_PREFETCH_FACTOR", "2"))
            if prefetch_factor <= 0:
                raise ValueError("ROBOMME_PREFETCH_FACTOR must be positive")

        generator = torch.Generator()
        generator.manual_seed(seed)
        if self._thread_data_loader:
            if num_workers <= 0:
                raise ValueError("ROBOMME_THREAD_DATA_LOADER requires num_workers > 0")
            self._data_loader = _ThreadBatchLoader(
                typing.cast(torch.utils.data.Dataset, dataset),
                batch_size=local_batch_size,
                shuffle=(sampler is None and shuffle),
                sampler=sampler,
                num_workers=num_workers,
                generator=generator,
                drop_last=True,
            )
        else:
            self._data_loader = torch.utils.data.DataLoader(
                typing.cast(torch.utils.data.Dataset, dataset),
                batch_size=local_batch_size,
                shuffle=(sampler is None and shuffle),  # Don't shuffle if using sampler
                sampler=sampler,
                num_workers=num_workers,
                multiprocessing_context=mp_context,
                persistent_workers=num_workers > 0,
                prefetch_factor=prefetch_factor,
                collate_fn=_collate_fn,
                worker_init_fn=_worker_init_fn,
                drop_last=True,
                generator=generator,
            )

    @property
    def torch_loader(self) -> torch.utils.data.DataLoader:
        return self._data_loader

    def __iter__(self):
        num_items = 0
        while True:
            data_iter = iter(self._data_loader)
            self._active_data_iter = data_iter
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                except StopIteration:
                    break  # We've exhausted the dataset. Create a new iterator and start over.
                num_items += 1
                if self._shared_memory_batches:
                    batch = _restore_shared_memory_batch(batch)
                # For JAX, convert to sharded arrays; for PyTorch, return torch tensors
                if self._sharding is not None:
                    yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)
                else:
                    yield jax.tree.map(torch.as_tensor, batch)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True

        if isinstance(self._data_loader, torch.utils.data.DataLoader):
            iterator = getattr(self._data_loader, "_iterator", None)
            if iterator is not None:
                iterator._shutdown_workers()
                self._data_loader._iterator = None
        else:
            active_iter = self._active_data_iter
            if active_iter is not None and hasattr(active_iter, "close"):
                active_iter.close()
            self._data_loader.close()
        self._active_data_iter = None

        if self._batch_shm_tempdir is not None:
            self._batch_shm_tempdir.cleanup()
            self._batch_shm_tempdir = None


class _ThreadBatchLoader:
    """Small map-style loader that parallelizes samples without process IPC."""

    def __init__(
        self,
        dataset: torch.utils.data.Dataset,
        *,
        batch_size: int,
        shuffle: bool,
        sampler: torch.utils.data.Sampler | None,
        num_workers: int,
        generator: torch.Generator,
        drop_last: bool,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.sampler = sampler
        self.generator = generator
        self.drop_last = drop_last
        self._executor = ThreadPoolExecutor(max_workers=num_workers, thread_name_prefix="robomme-loader")

    def __iter__(self):
        if self.sampler is not None:
            sampler = self.sampler
        elif self.shuffle:
            sampler = torch.utils.data.RandomSampler(self.dataset, generator=self.generator)
        else:
            sampler = torch.utils.data.SequentialSampler(self.dataset)
        batch_sampler = torch.utils.data.BatchSampler(sampler, self.batch_size, self.drop_last)

        # Match DataLoader's per-iterator generator advance.  RandomSampler is
        # lazy, so DataLoader consumes this base seed before its first randperm.
        torch.empty((), dtype=torch.int64).random_(generator=self.generator).item()
        def load_batch(indices):
            items = list(self._executor.map(self.dataset.__getitem__, indices))
            return jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)

        # Double-buffer whole batches.  The single producer thread performs
        # the next batch's sample reads and collation while the caller executes
        # the current batch on the accelerator.
        indices_iter = iter(batch_sampler)
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="robomme-prefetch") as prefetcher:
            try:
                future = prefetcher.submit(load_batch, next(indices_iter))
            except StopIteration:
                return
            while future is not None:
                batch = future.result()
                try:
                    future = prefetcher.submit(load_batch, next(indices_iter))
                except StopIteration:
                    future = None
                yield batch

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)


_PACKED_BATCH_KEY = "__robomme_packed_batch__"
_PACKED_SIZE_KEY = "__robomme_packed_size__"
_PACKED_SPECS_KEY = "__robomme_packed_specs__"
_PACKED_TREEDEF_KEY = "__robomme_packed_treedef__"


def _pack_shared_memory_batch(items):
    flattened = [jax.tree_util.tree_flatten(item) for item in items]
    leaves = [item[0] for item in flattened]
    treedef = flattened[0][1]
    if any(item_treedef != treedef for _, item_treedef in flattened[1:]):
        raise ValueError("Cannot collate items with different pytree structures")

    specs = []
    offset = 0
    columns = list(zip(*leaves))
    for values in columns:
        arrays = [np.asarray(value) for value in values]
        first = arrays[0]
        if any(array.shape != first.shape or array.dtype != first.dtype for array in arrays[1:]):
            raise ValueError("Cannot collate arrays with different shapes or dtypes")
        offset = (offset + 63) // 64 * 64
        shape = (len(arrays), *first.shape)
        nbytes = int(np.prod(shape, dtype=np.int64)) * first.dtype.itemsize
        dtype_name = "bfloat16" if first.dtype == ml_dtypes.bfloat16 else first.dtype.str
        specs.append((offset, nbytes, shape, dtype_name))
        offset += nbytes

    shared_dir = os.environ.get("ROBOMME_BATCH_SHM_DIR")
    if not shared_dir:
        raise RuntimeError("ROBOMME_BATCH_SHM_DIR is required for packed shared-memory batches")
    file_descriptor, packed_path = tempfile.mkstemp(prefix="batch-", suffix=".bin", dir=shared_dir)
    try:
        os.ftruncate(file_descriptor, offset)
    finally:
        os.close(file_descriptor)
    packed_array = np.memmap(packed_path, mode="r+", dtype=np.uint8, shape=(offset,))
    for values, (leaf_offset, nbytes, shape, dtype_name) in zip(columns, specs):
        dtype = ml_dtypes.bfloat16 if dtype_name == "bfloat16" else np.dtype(dtype_name)
        target = np.ndarray(shape, dtype=dtype, buffer=packed_array, offset=leaf_offset)
        for index, value in enumerate(values):
            target[index] = np.asarray(value)
    del packed_array

    return {
        _PACKED_BATCH_KEY: packed_path,
        _PACKED_SIZE_KEY: offset,
        _PACKED_SPECS_KEY: specs,
        _PACKED_TREEDEF_KEY: treedef,
    }


def _restore_shared_memory_batch(value):
    if isinstance(value, dict):
        packed_keys = {_PACKED_BATCH_KEY, _PACKED_SIZE_KEY, _PACKED_SPECS_KEY, _PACKED_TREEDEF_KEY}
        if set(value) == packed_keys:
            packed_path = os.path.realpath(value[_PACKED_BATCH_KEY])
            shared_dir = os.path.realpath(os.environ["ROBOMME_BATCH_SHM_DIR"])
            if os.path.dirname(packed_path) != shared_dir:
                raise ValueError(f"Packed batch path is outside the configured shared directory: {packed_path}")
            packed_size = int(value[_PACKED_SIZE_KEY])
            if os.path.getsize(packed_path) != packed_size:
                raise RuntimeError(f"Packed batch size changed before mapping: {packed_path}")
            packed_array = np.memmap(packed_path, mode="r", dtype=np.uint8, shape=(packed_size,))
            os.unlink(packed_path)
            leaves = []
            for offset, _, shape, dtype_name in value[_PACKED_SPECS_KEY]:
                dtype = ml_dtypes.bfloat16 if dtype_name == "bfloat16" else np.dtype(dtype_name)
                leaves.append(np.ndarray(shape, dtype=dtype, buffer=packed_array, offset=offset))
            return value[_PACKED_TREEDEF_KEY].unflatten(leaves)
        return {key: _restore_shared_memory_batch(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_restore_shared_memory_batch(item) for item in value)
    if isinstance(value, list):
        return [_restore_shared_memory_batch(item) for item in value]
    if isinstance(value, torch.Tensor):
        return value.numpy()
    return value


def _collate_fn(items):
    """Collate the batch elements into batched numpy arrays."""
    # Make sure to convert to numpy arrays before stacking since some of the incoming elements
    # may be JAX arrays.
    if os.environ.get("ROBOMME_SHARED_MEMORY_BATCHES", "0").lower() in {"1", "true", "yes"}:
        return _pack_shared_memory_batch(items)
    return jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)


def _worker_init_fn(worker_id: int) -> None:
    """Tell JAX inside the worker process not to preallocate the GPU memory."""
    # NOTE: This is called after jax is imported inside the worker process. This
    # means that this approach will not work for selecting the backend.
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
    sharing_strategy = os.environ.get("ROBOMME_TORCH_SHARING_STRATEGY")
    if sharing_strategy:
        torch.multiprocessing.set_sharing_strategy(sharing_strategy)


class RLDSDataLoader:
    """Shallow wrapper around the DROID data loader to make it compatible with openpi.

    All batching already happens in the DROID dataset, so we don't need to do anything here.
    """

    def __init__(
        self,
        dataset: DroidRldsDataset,
        *,
        sharding: jax.sharding.Sharding | None = None,
        num_batches: int | None = None,
    ):
        self._dataset = dataset
        self._num_batches = num_batches

        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if sharding is None:
            # Use data parallel sharding by default.
            sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )

        self._sharding = sharding
        self._num_batches = num_batches

    def __iter__(self):
        num_items = 0
        while True:
            data_iter = iter(self._dataset)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                except StopIteration:
                    break  # We've exhausted the dataset. Create a new iterator and start over.
                num_items += 1
                yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)


class DataLoaderImpl(DataLoader):
    def __init__(self, data_config: _config.DataConfig, data_loader: TorchDataLoader | RLDSDataLoader):
        self._data_config = data_config
        self._data_loader = data_loader

    def data_config(self) -> _config.DataConfig:
        return self._data_config

    def __iter__(self):
        for batch in self._data_loader:
            yield _model.Observation.from_dict(batch), batch["actions"]
