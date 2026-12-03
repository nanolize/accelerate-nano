import importlib.metadata
import math
from contextlib import suppress
from typing import Callable, Optional, Union

import torch
from packaging import version
from torch.utils.data import BatchSampler, DataLoader, IterableDataset, RandomSampler

from .logging import get_logger
from .state import DistributedType, GradientState, PartialState, is_torch_xla_available
from .utils import (
    RNGType,
    broadcast,
    broadcast_object_list,
    compare_versions,
    concatenate,
    find_batch_size,
    get_data_structure,
    initialize_tensors,
    is_datasets_available,
    is_torchdata_stateful_dataloader_available,
    send_to_device,
    slice_tensors,
    synchronize_rng_states,
)


logger = get_logger(__name__)

# The arguments of `DataLoader` with their defaults, read back from a dataloader to build its replacement.
_PYTORCH_DATALOADER_KWARGS = {
    "batch_size": 1,
    "shuffle": False,
    "sampler": None,
    "batch_sampler": None,
    "num_workers": 0,
    "collate_fn": None,
    "pin_memory": False,
    "drop_last": False,
    "timeout": 0,
    "worker_init_fn": None,
    "multiprocessing_context": None,
    "generator": None,
    "prefetch_factor": 2,
    "persistent_workers": False,
    "pin_memory_device": "",
    "in_order": True,
}


def _new_generator():
    return torch.Generator(device=torch.get_default_device())


def _random_seed():
    return int(torch.empty((), dtype=torch.int64).random_().item())


class SeedableRandomSampler(RandomSampler):
    """Shuffles with the seed `data_seed + epoch`, so every process draws the same order in each epoch."""

    def __init__(self, *args, **kwargs):
        data_seed = kwargs.pop("data_seed", None)
        super().__init__(*args, **kwargs)
        self.initial_seed = data_seed if data_seed is not None else torch.random.initial_seed()
        self.epoch = 0

    def __iter__(self):
        if self.generator is None:
            self.generator = _new_generator()
        self.generator.manual_seed(self.epoch + self.initial_seed)
        yield from super().__iter__()
        self.set_epoch(self.epoch + 1)

    def set_epoch(self, epoch: int):
        self.epoch = epoch


class BatchSamplerShard(BatchSampler):
    """This process's batches of `batch_sampler`; `even_batches` completes the last round with the first samples."""

    def __init__(
        self,
        batch_sampler: BatchSampler,
        num_processes: int = 1,
        process_index: int = 0,
        split_batches: bool = False,
        even_batches: bool = True,
    ):
        self.batch_sampler = batch_sampler
        self.num_processes = num_processes
        self.process_index = process_index
        self.split_batches = split_batches
        self.even_batches = even_batches
        self.batch_size = getattr(batch_sampler, "batch_size", None)
        self.drop_last = getattr(batch_sampler, "drop_last", False)
        if split_batches and (self.batch_size is None or self.batch_size % num_processes != 0):
            raise ValueError(
                f"To use `BatchSamplerShard` in `split_batches` mode, the batch size ({self.batch_size}) "
                f"needs to be a round multiple of the number of processes ({num_processes})."
            )

    @property
    def total_length(self):
        return len(self.batch_sampler)

    def __len__(self):
        total = len(self.batch_sampler)
        if self.split_batches:
            return total
        length, extra = divmod(total, self.num_processes)
        if extra == 0 or self.drop_last:
            return length
        return length + 1 if self.even_batches or self.process_index < extra else length

    def __iter__(self):
        return self._slices_of_batches() if self.split_batches else self._whole_batches()

    def _slices_of_batches(self):
        share = self.batch_sampler.batch_size // self.num_processes
        mine = slice(share * self.process_index, share * (self.process_index + 1))
        first = []
        for idx, batch in enumerate(self.batch_sampler):
            if idx == 0:
                first = batch
            if len(batch) == self.batch_size:
                yield batch[mine]
        if self.drop_last or len(first) == 0 or len(batch) >= self.batch_size:
            return
        if self.even_batches:
            filler = first
            while len(filler) < self.batch_size:
                filler = filler + filler
            yield (batch + filler)[mine]
        elif len(batch) > mine.start:
            yield batch[mine]

    def _whole_batches(self):
        n, rank, size = self.num_processes, self.process_index, self.batch_size

        def is_full(batch):
            return size is None or len(batch) == size

        # What the first round of batches holds, to complete the last round with: the batches themselves when
        # they have no fixed size, else their indices.
        head = []
        pending = None
        for idx, batch in enumerate(self.batch_sampler):
            if not self.drop_last and idx < n:
                if size is None:
                    head.append(batch)
                else:
                    head += batch
            if idx % n == rank:
                pending = batch
            # A round is only given out once its last batch is known to be full.
            if idx % n == n - 1 and is_full(batch):
                yield pending
                pending = None

        if self.drop_last or not head:
            return
        if not self.even_batches:
            if pending:
                yield pending
            return

        if pending and is_full(pending):
            yield pending
        while len(head) < (n if size is None else n * size):
            head += head
        if is_full(batch):
            batch = []
            idx += 1
        taken = 0
        while idx % n != 0 or len(batch) > 0:
            if size is None:
                batch = head[taken]
                taken += 1
            else:
                missing = size - len(batch)
                batch += head[taken : taken + missing]
                taken += missing
            if idx % n == rank:
                yield batch
            batch = []
            idx += 1


class IterableDatasetShard(IterableDataset):
    """This process's slice of each group of `batch_size * num_processes` elements (`batch_size` if split)."""

    def __init__(
        self,
        dataset: IterableDataset,
        batch_size: int = 1,
        drop_last: bool = False,
        num_processes: int = 1,
        process_index: int = 0,
        split_batches: bool = False,
    ):
        if split_batches and batch_size > 1 and batch_size % num_processes != 0:
            raise ValueError(
                f"To use `IterableDatasetShard` in `split_batches` mode, the batch size ({batch_size}) "
                f"needs to be a round multiple of the number of processes ({num_processes})."
            )
        self.dataset: IterableDataset = dataset
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.num_processes = num_processes
        self.process_index = process_index
        self.split_batches = split_batches

    def set_epoch(self, epoch):
        self.epoch = epoch
        if hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(epoch)

    def __len__(self):
        group_size = self.batch_size * self.num_processes
        if self.drop_last:
            return len(self.dataset) // group_size * self.batch_size
        return math.ceil(len(self.dataset) / group_size) * self.batch_size

    def __iter__(self):
        if not hasattr(self.dataset, "set_epoch") and isinstance(
            getattr(self.dataset, "generator", None), torch.Generator
        ):
            self.dataset.generator.manual_seed(self.epoch)
        if self.split_batches:
            group_size, share = self.batch_size, self.batch_size // self.num_processes
        else:
            group_size, share = self.batch_size * self.num_processes, self.batch_size
        mine = slice(self.process_index * share, (self.process_index + 1) * share)

        first_group = None
        group = []
        for element in self.dataset:
            group.append(element)
            if len(group) == group_size:
                yield from group[mine]
                if first_group is None:
                    first_group = group
                group = []
        if not self.drop_last and group:
            if first_group is None:
                first_group = group.copy()
            while len(group) < group_size:
                group += first_group
            yield from group[mine]


class DataLoaderStateMixin:
    """Registers the iteration with `GradientState`; `remainder` is the size of the last batch, -1 if unknown."""

    def __init_subclass__(cls, **kwargs):
        cls.end_of_dataloader = False
        cls.remainder = -1

    def reset(self):
        self.end_of_dataloader = False
        self.remainder = -1

    def begin(self):
        self.reset()
        with suppress(Exception):
            if not self._drop_last:
                length = getattr(self.dataset, "total_dataset_length", len(self.dataset))
                self.remainder = length % self.total_batch_size
        self.gradient_state._add_dataloader(self)

    def end(self):
        self.gradient_state._remove_dataloader(self)


class DataLoaderAdapter:
    """Delegates to `base_dataloader`, a `DataLoader` or torchdata `StatefulDataLoader`, and reports its class."""

    def __init__(self, dataset, use_stateful_dataloader=False, batch_sampler=None, **kwargs):
        self.use_stateful_dataloader = use_stateful_dataloader
        loader_class = DataLoader
        if use_stateful_dataloader:
            if not is_torchdata_stateful_dataloader_available():
                raise ImportError(
                    "StatefulDataLoader is not available. Please install torchdata version 0.8.0 or higher to use it."
                )
            from torchdata.stateful_dataloader import StatefulDataLoader as loader_class

            torchdata_version = version.parse(importlib.metadata.version("torchdata"))
            if "in_order" in kwargs and compare_versions(torchdata_version, "<", "0.11"):
                kwargs.pop("in_order")
        self.base_dataloader = loader_class(dataset, batch_sampler=batch_sampler, **kwargs)
        if hasattr(self.base_dataloader, "state_dict"):
            self.dl_state_dict = self.base_dataloader.state_dict()

    def __getattr__(self, name):
        if name == "base_dataloader":  # not set yet: would recurse forever
            raise AttributeError()
        return getattr(self.base_dataloader, name)

    def state_dict(self):
        return self.dl_state_dict

    def load_state_dict(self, state_dict):
        self.base_dataloader.load_state_dict(state_dict)

    @property
    def __class__(self):
        return self.base_dataloader.__class__

    def __len__(self):
        return len(self.base_dataloader)

    def adjust_state_dict_for_prefetch(self):
        """Takes back the batches that the other processes of a distributed run consumed beyond this one's."""
        state = PartialState()
        if state.distributed_type == DistributedType.NO:
            return
        factor = state.num_processes - 1
        # Loaders with workers do not have all of these counters.
        for key in ("_sampler_iter_yielded", "_num_yielded"):
            if self.dl_state_dict.get(key, 0) > 0:
                self.dl_state_dict[key] -= factor
        sampler_state = self.dl_state_dict.get("_index_sampler_state")
        if sampler_state is not None and sampler_state.get("samples_yielded", 0) > 0:
            sampler_state["samples_yielded"] -= self.batch_size * factor

    def _update_state_dict(self):
        # The base dataloader is iterated ahead of the batches given out, so the state to resume from is
        # recorded here, before each fetch, and not read from the base dataloader on demand.
        if hasattr(self.base_dataloader, "state_dict"):
            self.dl_state_dict = self.base_dataloader.state_dict()
            self.adjust_state_dict_for_prefetch()
            self.dl_state_dict["_iterator_finished"] = self.end_of_dataloader


def _set_epoch(obj, epoch):
    if hasattr(obj, "set_epoch"):
        obj.set_epoch(epoch)
        return True
    return False


class DataLoaderShard(DataLoaderAdapter, DataLoaderStateMixin):
    def __init__(
        self,
        dataset,
        device=None,
        rng_types=None,
        synchronized_generator=None,
        skip_batches=0,
        use_stateful_dataloader=False,
        _drop_last: bool = False,
        _non_blocking: bool = False,
        torch_device_mesh=None,
        iteration=0,
        **kwargs,
    ):
        super().__init__(dataset, use_stateful_dataloader=use_stateful_dataloader, **kwargs)
        self.device = device
        self.rng_types = rng_types
        self.synchronized_generator = synchronized_generator
        self.skip_batches = skip_batches
        self.gradient_state = GradientState()
        self._drop_last = _drop_last
        self._non_blocking = _non_blocking
        self.torch_device_mesh = torch_device_mesh
        self.iteration = iteration

    def adjust_state_dict_for_prefetch(self):
        # Each process iterates its own shard, and the state is recorded before the look-ahead fetch.
        pass

    def __iter__(self):
        if self.rng_types is not None:
            synchronize_rng_states(self.rng_types, self.synchronized_generator)
        self.begin()
        self.set_epoch(self.iteration)

        # One batch is fetched ahead, to know which batch is the last when it is given out.
        batches = self.base_dataloader.__iter__()
        exhausted = object()
        batch = next(batches, exhausted)
        batch_index = 0
        while batch is not exhausted:
            if self.device is not None:
                batch = send_to_device(batch, self.device, non_blocking=self._non_blocking)
            self._update_state_dict()
            following = next(batches, exhausted)
            if following is exhausted:
                self.end_of_dataloader = True
                self._update_state_dict()
            if batch_index >= self.skip_batches:
                yield batch
            batch_index += 1
            batch = following
        if batch_index:
            self.iteration += 1
        self.end()

    def __reduce__(self):
        return (DataLoaderShard, *super().__reduce__()[1:])

    def set_epoch(self, epoch: int):
        self.iteration = epoch
        batch_sampler = self.batch_sampler
        _set_epoch(batch_sampler, epoch)
        _set_epoch(getattr(batch_sampler, "sampler", None), epoch)
        if not _set_epoch(getattr(getattr(batch_sampler, "batch_sampler", None), "sampler", None), epoch):
            _set_epoch(self.dataset, epoch)

    @property
    def total_batch_size(self):
        batch_sampler = self.sampler if isinstance(self.sampler, BatchSampler) else self.batch_sampler
        while isinstance(batch_sampler, SkipBatchSampler):
            batch_sampler = batch_sampler.batch_sampler
        if getattr(batch_sampler, "split_batches", False):
            return batch_sampler.batch_size
        return batch_sampler.batch_size * getattr(batch_sampler, "num_processes", 1)

    @property
    def total_dataset_length(self):
        return self.dataset.total_length if hasattr(self.dataset, "total_length") else len(self.dataset)

    def get_sampler(self):
        return get_sampler(self)

    def set_sampler(self, sampler):
        _set_sampler(self, sampler)


if is_torch_xla_available():
    import torch_xla.distributed.parallel_loader as xpl

    class MpDeviceLoaderWrapper(xpl.MpDeviceLoader):
        """Synchronizes the RNGs before the XLA loader starts its threads, instead of in the wrapped dataloader."""

        def __init__(self, dataloader: DataLoaderShard, device: torch.device):
            super().__init__(dataloader, device)
            self._rng_types = self._loader.rng_types
            self._loader.rng_types = None
            self.device = device

        def __iter__(self):
            if self._rng_types is not None:
                synchronize_rng_states(self._rng_types, self._loader.synchronized_generator)
            return super().__iter__()

        def set_epoch(self, epoch: int):
            if hasattr(self.dataloader, "set_epoch"):
                self.dataloader.set_epoch(epoch)

        @property
        def total_batch_size(self):
            return self._loader.total_batch_size

        @property
        def total_dataset_length(self):
            return self._loader.total_dataset_length

        @property
        def batch_sampler(self):
            return self._loader.batch_sampler

        @property
        def dataloader(self):
            return self._loader


class DataLoaderDispatcher(DataLoaderAdapter, DataLoaderStateMixin):
    """Only process 0 reads the data; every process takes its slice of each broadcast batch with `slice_fn`."""

    def __init__(
        self,
        dataset,
        split_batches: bool = False,
        skip_batches=0,
        use_stateful_dataloader=False,
        _drop_last: bool = False,
        _non_blocking: bool = False,
        slice_fn=None,
        torch_device_mesh=None,
        iteration=0,
        **kwargs,
    ):
        from torch.utils.data.datapipes.iter.combinatorics import ShufflerIterDataPipe

        # Building a DataLoader resets the shuffling of a DataPipe.
        shuffle = isinstance(dataset, ShufflerIterDataPipe) and dataset._shuffle_enabled
        super().__init__(dataset, use_stateful_dataloader=use_stateful_dataloader, **kwargs)
        self.split_batches = split_batches
        if shuffle:
            torch.utils.data.graph_settings.apply_shuffle_settings(dataset, shuffle=shuffle)

        self.gradient_state = GradientState()
        self.state = PartialState()
        self._drop_last = _drop_last
        self._non_blocking = _non_blocking
        self.skip_batches = skip_batches
        self.torch_device_mesh = torch_device_mesh
        self.slice_fn = slice_tensors if slice_fn is None else slice_fn
        self.iteration = iteration

        # With tensor parallelism alone all ranks get the same batch; the mesh matters in no other case.
        self.submesh_tp = self.submesh_dp = self.submesh_fsdp = None
        if torch_device_mesh and "tp" in torch_device_mesh.mesh_dim_names:
            self.submesh_tp = torch_device_mesh["tp"]
            if "dp" in torch_device_mesh.mesh_dim_names:
                self.submesh_dp = torch_device_mesh["dp"]
            if "fsdp" in torch_device_mesh.mesh_dim_names:
                self.submesh_fsdp = torch_device_mesh["fsdp"]
        if self.submesh_tp and (self.submesh_dp or self.submesh_fsdp):
            raise ValueError("TP + (DP/FSDP) is not yet supported in dispatch mode")

    def _fetch_batches(self, iterator):
        """Returns `(batch, [structure of the batch, stop])`; `batch` is None on all processes but 0."""
        batch, batches = None, []
        if self.state.process_index != 0:
            batch_info = [None, self._stop_iteration]
        else:

            def fetch():
                self._update_state_dict()
                return next(iterator)

            try:
                if self.split_batches:
                    if self.submesh_tp:
                        logger.warning(
                            "Use of split_batches for TP would need the dataloader to produce duplicate batches,"
                            "otherwise, use dispatch_batches=True instead."
                        )
                    batch = fetch()
                else:
                    if self.submesh_tp:
                        batches = [fetch()] * self.state.num_processes
                    else:
                        for _ in range(self.state.num_processes):
                            batches.append(fetch())
                    try:
                        batch = concatenate(batches, dim=0)
                    except RuntimeError as e:
                        raise RuntimeError(
                            "You can't use batches of different size with `dispatch_batches=True` or when using an `IterableDataset`."
                            "either pass `dispatch_batches=False` and have each process fetch its own batch "
                            " or pass `split_batches=True`. By doing so, the main process will fetch a full batch and "
                            "slice it into `num_processes` batches for each process."
                        ) from e
                batch_info = [get_data_structure(batch), False]
            except StopIteration:
                batch_info = [None, True]

        broadcast_object_list(batch_info)
        self._stop_iteration = batch_info[1]
        if self._stop_iteration and not self.split_batches and not self._drop_last:
            # What was fetched before the end makes a last, smaller batch.
            if self.state.process_index == 0 and len(batches) > 0:
                batch = concatenate(batches, dim=0)
                batch_info = [get_data_structure(batch), False]
            else:
                batch_info = [None, True]
            broadcast_object_list(batch_info)
        return batch, batch_info

    def __iter__(self):
        self.begin()
        self.set_epoch(self.iteration)
        process_index, num_processes = self.state.process_index, self.state.num_processes
        slice_kwargs = {"process_index": process_index, "num_processes": num_processes}

        # Every process creates the iterator (DataPipes share their seed that way), only process 0 advances it.
        main_iterator = self.base_dataloader.__iter__()
        self._stop_iteration = False
        first_batch = None
        fetched = self._fetch_batches(main_iterator)
        batch_index = 0
        stop_iteration = False
        while not stop_iteration:
            batch, batch_info = fetched
            if process_index != 0:
                batch = initialize_tensors(batch_info[0])
            batch = send_to_device(batch, self.state.device, non_blocking=self._non_blocking)
            batch = broadcast(batch, from_process=0)

            if not self._drop_last and first_batch is None:
                # Enough of the first batch to complete the last one.
                first_batch = self.slice_fn(batch, slice(0, num_processes), **slice_kwargs)
            if batch is None:
                raise ValueError(
                    f"Batch does not contain any data (`{batch}`). At the end of all iterable data available before expected stop iteration."
                )

            observed_batch_size = find_batch_size(batch)
            batch_size = observed_batch_size // num_processes
            stop_iteration = self._stop_iteration
            if not stop_iteration:
                # Fetched now, to know whether this batch is the last.
                fetched = self._fetch_batches(main_iterator)
                stop_iteration = self._stop_iteration and fetched[1][0] is None

            if not self._drop_last and stop_iteration and observed_batch_size % num_processes != 0:
                batch = concatenate([batch, first_batch], dim=0)
                batch_size += 1
            batch = self.slice_fn(
                batch, slice(process_index * batch_size, (process_index + 1) * batch_size), **slice_kwargs
            )

            if stop_iteration:
                self.end_of_dataloader = True
                self._update_state_dict()
                self.remainder = observed_batch_size
            if batch_index >= self.skip_batches:
                yield batch
            batch_index += 1
        self.iteration += 1
        self.end()

    def set_epoch(self, epoch: int):
        self.iteration = epoch
        if not _set_epoch(getattr(self.batch_sampler, "sampler", None), epoch):
            _set_epoch(self.dataset, epoch)

    def __len__(self):
        whole_length = len(self.base_dataloader)
        if self.split_batches:
            return whole_length
        if self._drop_last:
            return whole_length // self.state.num_processes
        return math.ceil(whole_length / self.state.num_processes)

    def __reduce__(self):
        return (DataLoaderDispatcher, *super().__reduce__()[1:])

    @property
    def total_batch_size(self):
        dataset = self.dataset
        return dataset.batch_size if self.split_batches else dataset.batch_size * dataset.num_processes

    @property
    def total_dataset_length(self):
        return len(self.dataset)

    def get_sampler(self):
        return get_sampler(self)

    def set_sampler(self, sampler):
        _set_sampler(self, sampler)


def get_sampler(dataloader):
    """The sampler under the batch sampler, which is the dataloader's `sampler` when that was given batches."""
    batch_sampler = dataloader.sampler if isinstance(dataloader.sampler, BatchSampler) else dataloader.batch_sampler
    return getattr(batch_sampler, "sampler", None)


def _set_sampler(dataloader, sampler):
    if isinstance(dataloader.sampler, BatchSampler):
        dataloader.sampler.sampler = sampler
    else:
        dataloader.batch_sampler.sampler = sampler
        if hasattr(dataloader.batch_sampler, "batch_sampler"):
            dataloader.batch_sampler.batch_sampler.sampler = sampler


def _carried_kwargs(dataloader):
    # Batch size, sampling and drop_last are what the new batch sampler stands for.
    replaced = ("batch_size", "shuffle", "sampler", "batch_sampler", "drop_last")
    return {
        k: getattr(dataloader, k, default) for k, default in _PYTORCH_DATALOADER_KWARGS.items() if k not in replaced
    }


def prepare_data_loader(
    dataloader: DataLoader,
    device: Optional[torch.device] = None,
    num_processes: Optional[int] = None,
    process_index: Optional[int] = None,
    split_batches: bool = False,
    put_on_device: bool = False,
    rng_types: Optional[list[Union[str, RNGType]]] = None,
    dispatch_batches: Optional[bool] = None,
    even_batches: bool = True,
    slice_fn_for_dispatch: Optional[Callable] = None,
    use_seedable_sampler: bool = False,
    data_seed: Optional[int] = None,
    non_blocking: bool = False,
    use_stateful_dataloader: bool = False,
    torch_device_mesh=None,
) -> DataLoader:
    """`dispatch_batches` defaults to True for an iterable dataset when `put_on_device`."""
    if dispatch_batches is None:
        dispatch_batches = put_on_device and isinstance(dataloader.dataset, IterableDataset)
    if dispatch_batches and not put_on_device:
        raise ValueError("Using `dispatch_batches=True` requires `put_on_device=True`.")

    state = PartialState()
    if num_processes is None:
        num_processes = state.num_processes
    if process_index is None:
        process_index = state.process_index

    if torch_device_mesh:
        # Ranks of one tensor (or context) parallel group get the same batches.
        def mesh_size(name):
            return torch_device_mesh[name].size() if name in torch_device_mesh.mesh_dim_names else 1

        if state.distributed_type == DistributedType.DEEPSPEED:
            process_index //= mesh_size("tp")
            num_processes //= mesh_size("tp")
        else:
            process_index //= mesh_size("tp") * mesh_size("cp")
            num_processes = mesh_size("dp_shard") * mesh_size("dp_replicate")

    if split_batches:
        batch_size = dataloader.batch_size
        if batch_size is None:
            if not hasattr(dataloader.batch_sampler, "batch_size"):
                raise ValueError(
                    "In order to use `split_batches==True` you must have a `batch_size` attribute either in the passed "
                    "`dataloader` or `dataloader.batch_sampler` objects, and it has to return a natural number. "
                    "Your `dataloader.batch_size` is None and `dataloader.batch_sampler` "
                    f"(`{type(dataloader.batch_sampler)}`) does not have the `batch_size` attribute set."
                )
            batch_size = dataloader.batch_sampler.batch_size
        if batch_size > 1 and batch_size % num_processes != 0:
            raise ValueError(
                f"To use a `DataLoader` in `split_batches` mode, the batch size ({dataloader.batch_size}) "
                f"needs to be a round multiple of the number of processes ({num_processes})."
            )

    new_dataset = dataloader.dataset
    # A dataloader makes a batch sampler for an iterable dataset, but accepts none for it.
    new_batch_sampler = None if isinstance(new_dataset, IterableDataset) else dataloader.batch_sampler
    sampler_is_batch_sampler = isinstance(dataloader.sampler, BatchSampler)
    synchronized_generator = None

    sampler = get_sampler(dataloader)
    if isinstance(sampler, RandomSampler) and use_seedable_sampler:
        sampler = SeedableRandomSampler(
            data_source=sampler.data_source,
            replacement=sampler.replacement,
            num_samples=sampler._num_samples,
            generator=getattr(sampler, "generator", _new_generator()),
            data_seed=data_seed,
        )

    if isinstance(dataloader.sampler, RandomSampler) and state.distributed_type == DistributedType.XLA:
        generator = _new_generator()
        generator.manual_seed(_random_seed())
        dataloader.generator = generator
        dataloader.sampler.generator = generator

    if (num_processes != 1 or state.distributed_type == DistributedType.MEGATRON_LM) and not dispatch_batches:
        if is_datasets_available():
            from datasets import IterableDataset as DatasetsIterableDataset
        if (
            is_datasets_available()
            and isinstance(new_dataset, DatasetsIterableDataset)
            and not split_batches
            and new_dataset.n_shards >= num_processes
        ):
            new_dataset = new_dataset.shard(num_shards=num_processes, index=process_index)
        elif isinstance(new_dataset, IterableDataset):
            if getattr(new_dataset, "generator", None) is not None:
                synchronized_generator = new_dataset.generator
            new_dataset = IterableDatasetShard(
                new_dataset,
                batch_size=dataloader.batch_size,
                drop_last=dataloader.drop_last,
                num_processes=num_processes,
                process_index=process_index,
                split_batches=split_batches,
            )
        else:
            if not use_seedable_sampler and hasattr(sampler, "generator"):
                if sampler.generator is None:
                    sampler.generator = _new_generator()
                    sampler.generator.manual_seed(_random_seed())
                synchronized_generator = sampler.generator
            new_batch_sampler = BatchSamplerShard(
                dataloader.sampler if sampler_is_batch_sampler else dataloader.batch_sampler,
                num_processes=num_processes,
                process_index=process_index,
                split_batches=split_batches,
                even_batches=even_batches,
            )

    if rng_types is not None and synchronized_generator is None and "generator" in rng_types:
        rng_types.remove("generator")

    kwargs = _carried_kwargs(dataloader)
    if new_batch_sampler is None:
        kwargs["drop_last"] = dataloader.drop_last
        kwargs["batch_size"] = dataloader.batch_size
        if split_batches and not dispatch_batches:
            kwargs["batch_size"] //= num_processes
    kwargs.update(
        _drop_last=dataloader.drop_last, _non_blocking=non_blocking, use_stateful_dataloader=use_stateful_dataloader
    )

    if dispatch_batches:
        kwargs.pop("generator")
        dataloader = DataLoaderDispatcher(
            new_dataset,
            split_batches=split_batches,
            batch_sampler=new_batch_sampler,
            slice_fn=slice_fn_for_dispatch,
            torch_device_mesh=torch_device_mesh,
            **kwargs,
        )
    else:
        if sampler_is_batch_sampler:
            kwargs.update(sampler=new_batch_sampler, batch_size=dataloader.batch_size)
        else:
            kwargs["batch_sampler"] = new_batch_sampler
        dataloader = DataLoaderShard(
            new_dataset,
            device=device if put_on_device and state.distributed_type != DistributedType.XLA else None,
            rng_types=rng_types,
            synchronized_generator=synchronized_generator,
            **kwargs,
        )

    if isinstance(sampler, SeedableRandomSampler) and use_seedable_sampler:
        dataloader.set_sampler(sampler)
    if state.distributed_type == DistributedType.XLA:
        return MpDeviceLoaderWrapper(dataloader, device)
    return dataloader


class SkipBatchSampler(BatchSampler):
    def __init__(self, batch_sampler, skip_batches=0):
        self.batch_sampler = batch_sampler
        self.skip_batches = skip_batches

    def __iter__(self):
        for index, samples in enumerate(self.batch_sampler):
            if index >= self.skip_batches:
                yield samples

    @property
    def total_length(self):
        return len(self.batch_sampler)

    def __len__(self):
        return len(self.batch_sampler) - self.skip_batches


class SkipDataLoader(DataLoaderAdapter, DataLoaderStateMixin):
    def __init__(self, dataset, skip_batches=0, use_stateful_dataloader=False, **kwargs):
        super().__init__(dataset, use_stateful_dataloader=use_stateful_dataloader, **kwargs)
        self.skip_batches = skip_batches
        self.gradient_state = GradientState()

    def __iter__(self):
        self.begin()
        for index, batch in enumerate(self.base_dataloader.__iter__()):
            if index >= self.skip_batches:
                self._update_state_dict()
                yield batch
        self.end()

    def __len__(self):
        return len(self.base_dataloader) - self.skip_batches

    def __reduce__(self):
        return (SkipDataLoader, *super().__reduce__()[1:])


def skip_first_batches(dataloader, num_batches=0):
    state = PartialState()
    if state.distributed_type == DistributedType.XLA:
        device = dataloader.device
        dataloader = dataloader.dataloader

    dataset = dataloader.dataset
    kwargs = _carried_kwargs(dataloader)
    is_iterable = isinstance(dataset, IterableDataset)
    sampler_is_batch_sampler = not is_iterable and isinstance(dataloader.sampler, BatchSampler)
    if is_iterable:
        # No batch sampler to skip in: the dataloader itself has to pass over the batches.
        new_batch_sampler = None
        kwargs["drop_last"] = dataloader.drop_last
        kwargs["batch_size"] = dataloader.batch_size
        skipping = {"skip_batches": num_batches}
    else:
        new_batch_sampler = SkipBatchSampler(
            dataloader.sampler if sampler_is_batch_sampler else dataloader.batch_sampler, skip_batches=num_batches
        )
        skipping = {}

    if isinstance(dataloader, (DataLoaderDispatcher, DataLoaderShard)):
        kwargs.update(
            skipping,
            _drop_last=dataloader._drop_last,
            _non_blocking=dataloader._non_blocking,
            torch_device_mesh=dataloader.torch_device_mesh,
            iteration=dataloader.iteration,
        )
    if isinstance(dataloader, DataLoaderDispatcher):
        dataloader = DataLoaderDispatcher(
            dataset,
            split_batches=dataloader.split_batches,
            batch_sampler=new_batch_sampler,
            slice_fn=dataloader.slice_fn,
            **kwargs,
        )
    elif isinstance(dataloader, DataLoaderShard):
        if sampler_is_batch_sampler:
            kwargs.update(sampler=new_batch_sampler, batch_size=dataloader.batch_size)
        elif not is_iterable:
            kwargs["batch_sampler"] = new_batch_sampler
        dataloader = DataLoaderShard(
            dataset,
            device=dataloader.device,
            rng_types=dataloader.rng_types,
            synchronized_generator=dataloader.synchronized_generator,
            **kwargs,
        )
    elif is_iterable:
        dataloader = SkipDataLoader(dataset, skip_batches=num_batches, **kwargs)
    else:
        dataloader = DataLoader(dataset, batch_sampler=new_batch_sampler, **kwargs)

    if state.distributed_type == DistributedType.XLA:
        dataloader = MpDeviceLoaderWrapper(dataloader, device)
    return dataloader
