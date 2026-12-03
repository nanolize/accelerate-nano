"""Edges of the data loader leaf: each function gives one input and returns plain values."""

import torch
from torch.utils.data import BatchSampler, DataLoader, IterableDataset

from accelerate.data_loader import (
    BatchSamplerShard,
    DataLoaderDispatcher,
    DataLoaderShard,
    IterableDatasetShard,
    SeedableRandomSampler,
    SkipBatchSampler,
    SkipDataLoader,
    prepare_data_loader,
    skip_first_batches,
)
from accelerate.state import PartialState


class Counting(IterableDataset):
    def __init__(self, length):
        self.length = length

    def __iter__(self):
        return iter(range(self.length))

    def __len__(self):
        return self.length


def on_cpu():
    return PartialState(cpu=True).num_processes


def scenario_batch_sampler_shard_four_processes_eleven_samples():
    batch_sampler = BatchSampler(range(11), batch_size=2, drop_last=False)
    shards = [BatchSamplerShard(batch_sampler, 4, index) for index in range(4)]
    return [[list(shard), len(shard), shard.total_length] for shard in shards]


def scenario_batch_sampler_shard_four_processes_uneven_batches():
    batch_sampler = BatchSampler(range(11), batch_size=2, drop_last=False)
    shards = [BatchSamplerShard(batch_sampler, 4, index, even_batches=False) for index in range(4)]
    return [[list(shard), len(shard)] for shard in shards]


def scenario_batch_sampler_shard_split_batch_of_eight_between_four():
    batch_sampler = BatchSampler(range(13), batch_size=8, drop_last=False)
    shards = [BatchSamplerShard(batch_sampler, 4, index, split_batches=True) for index in range(4)]
    return [[list(shard), len(shard)] for shard in shards]


def scenario_batch_sampler_shard_split_batch_size_five_two_processes():
    return BatchSamplerShard(BatchSampler(range(10), batch_size=5, drop_last=False), 2, 0, split_batches=True)


def scenario_iterable_shard_four_processes_nine_samples():
    shards = [
        IterableDatasetShard(Counting(9), batch_size=2, num_processes=4, process_index=index) for index in range(4)
    ]
    return [[list(shard), len(shard)] for shard in shards]


def scenario_iterable_shard_split_batch_size_six_four_processes():
    return IterableDatasetShard(Counting(9), batch_size=6, num_processes=4, split_batches=True)


def scenario_seedable_sampler_three_epochs_of_seed_zero():
    sampler = SeedableRandomSampler(range(5), data_seed=0)
    return [list(sampler), list(sampler), list(sampler), sampler.epoch]


def scenario_skipping_sampler_skip_one_of_three():
    skipping = SkipBatchSampler(BatchSampler(range(5), batch_size=2, drop_last=False), skip_batches=1)
    return [list(skipping), len(skipping), skipping.total_length]


def scenario_skipping_loader_skip_one_twice():
    on_cpu()
    dataloader = SkipDataLoader(list(range(5)), skip_batches=1, batch_size=2)
    first = [batch.tolist() for batch in dataloader]
    second = [batch.tolist() for batch in dataloader]
    return [first, second, len(dataloader)]


def scenario_shard_state_after_each_batch_of_five_samples():
    on_cpu()
    dataloader = DataLoaderShard(list(range(5)), batch_size=2)
    seen = [[batch.tolist(), dataloader.end_of_dataloader, dataloader.remainder] for batch in dataloader]
    return [seen, dataloader.iteration, dataloader.total_batch_size, dataloader.total_dataset_length]


def scenario_dispatcher_state_after_each_batch_of_five_samples():
    on_cpu()
    dataloader = DataLoaderDispatcher(list(range(5)), batch_size=2)
    seen = [[batch.tolist(), dataloader.end_of_dataloader, dataloader.remainder] for batch in dataloader]
    return [seen, dataloader.iteration, len(dataloader), dataloader.total_dataset_length]


def scenario_prepare_three_processes_ten_samples():
    on_cpu()
    result = []
    for process_index in range(3):
        prepared = prepare_data_loader(
            DataLoader(list(range(10)), batch_size=2), num_processes=3, process_index=process_index
        )
        result.append([[batch.tolist() for batch in prepared], len(prepared), prepared.total_batch_size])
    return result


def scenario_prepare_split_batch_size_three_two_processes():
    on_cpu()
    return prepare_data_loader(DataLoader(list(range(10)), batch_size=3), num_processes=2, split_batches=True)


def scenario_prepare_dispatch_without_put_on_device():
    on_cpu()
    return prepare_data_loader(DataLoader(list(range(10)), batch_size=3), dispatch_batches=True)


def scenario_skip_two_batches_of_prepared_second_process():
    on_cpu()
    prepared = prepare_data_loader(DataLoader(list(range(12)), batch_size=2), num_processes=2, process_index=1)
    resumed = skip_first_batches(prepared, num_batches=2)
    seen = [[batch.tolist(), resumed.end_of_dataloader] for batch in resumed]
    return [seen, len(resumed), resumed.total_batch_size, resumed.remainder]


def scenario_prepare_seedable_sampler_seed_three_two_epochs():
    on_cpu()
    prepared = prepare_data_loader(
        DataLoader(list(range(6)), batch_size=2, shuffle=True), use_seedable_sampler=True, data_seed=3
    )
    first = [batch.tolist() for batch in prepared]
    second = [batch.tolist() for batch in prepared]
    return [first, second, prepared.iteration, torch.get_default_device().type]
