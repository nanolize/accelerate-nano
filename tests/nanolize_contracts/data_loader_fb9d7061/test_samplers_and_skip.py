"""SeedableRandomSampler, SkipBatchSampler, SkipDataLoader and skip_first_batches."""

import pickle

import pytest
import torch
from torch.utils.data import BatchSampler, DataLoader, IterableDataset, RandomSampler

from accelerate.data_loader import (
    DataLoaderDispatcher,
    DataLoaderShard,
    SeedableRandomSampler,
    SkipBatchSampler,
    SkipDataLoader,
    prepare_data_loader,
    skip_first_batches,
)
from accelerate.state import GradientState, PartialState


@pytest.fixture(autouse=True)
def cpu_state():
    # Name the processor: every loader of this file works on the CPU, in one process.
    state = PartialState(cpu=True)
    assert state.num_processes == 1
    return state


class Counting(IterableDataset):
    def __init__(self, length):
        self.length = length

    def __iter__(self):
        return iter(range(self.length))

    def __len__(self):
        return self.length


def reference_order(length, seed):
    """What a RandomSampler of torch draws from a generator with that seed."""
    return list(RandomSampler(range(length), generator=torch.Generator().manual_seed(seed)))


def batches(dataloader):
    return [batch.tolist() for batch in dataloader]


# --- SeedableRandomSampler -------------------------------------------------------------------


def test_seedable_sampler_draws_from_data_seed_plus_epoch():
    sampler = SeedableRandomSampler(range(6), data_seed=7)
    assert isinstance(sampler, RandomSampler)
    assert sampler.epoch == 0
    assert len(sampler) == 6
    first = list(sampler)
    assert first == reference_order(6, 7)
    assert first == [3, 0, 1, 5, 2, 4]
    assert sorted(first) == [0, 1, 2, 3, 4, 5]
    # A finished pass moves to the next epoch, whose seed is data_seed + 1.
    assert sampler.epoch == 1
    second = list(sampler)
    assert second == reference_order(6, 8)
    assert second == [3, 4, 0, 2, 5, 1]
    assert sampler.epoch == 2


def test_seedable_sampler_set_epoch_replays_an_epoch():
    sampler = SeedableRandomSampler(range(6), data_seed=7)
    first = list(sampler)
    list(sampler)
    sampler.set_epoch(0)
    assert sampler.epoch == 0
    assert list(sampler) == first
    assert sampler.epoch == 1
    sampler.set_epoch(10)
    assert sampler.epoch == 10
    assert list(sampler) == reference_order(6, 17)
    assert sampler.epoch == 11


def test_seedable_sampler_epoch_moves_only_when_a_pass_is_finished():
    sampler = SeedableRandomSampler(range(6), data_seed=7)
    iterator = iter(sampler)
    assert next(iterator) == 3
    assert sampler.epoch == 0
    assert list(iterator) == [0, 1, 5, 2, 4]
    assert sampler.epoch == 1


def test_two_seedable_samplers_with_one_seed_agree_and_other_seeds_differ():
    one = SeedableRandomSampler(range(20), data_seed=3)
    two = SeedableRandomSampler(range(20), data_seed=3)
    other = SeedableRandomSampler(range(20), data_seed=4)
    order = list(one)
    assert list(two) == order
    assert list(other) != order
    # Epoch 1 of seed 3 is epoch 0 of seed 4.
    assert list(one) == reference_order(20, 4)


def test_seedable_sampler_without_data_seed_uses_the_seed_of_torch():
    torch.manual_seed(11)
    sampler = SeedableRandomSampler(range(6))
    assert list(sampler) == reference_order(6, 11)
    assert list(sampler) == reference_order(6, 12)


def test_seedable_sampler_reseeds_a_generator_it_is_given():
    generator = torch.Generator()
    generator.manual_seed(999)
    sampler = SeedableRandomSampler(range(6), generator=generator, data_seed=7)
    assert list(sampler) == reference_order(6, 7)
    assert list(sampler) == reference_order(6, 8)


def test_seedable_sampler_passes_random_sampler_arguments_on():
    sampler = SeedableRandomSampler(range(4), replacement=True, num_samples=6, data_seed=3)
    assert len(sampler) == 6
    drawn = list(sampler)
    assert drawn == list(
        RandomSampler(range(4), replacement=True, num_samples=6, generator=torch.Generator().manual_seed(3))
    )
    assert len(drawn) == 6
    assert set(drawn) <= {0, 1, 2, 3}


# --- SkipBatchSampler ------------------------------------------------------------------------


def test_skip_batch_sampler_skips_the_first_batches():
    batch_sampler = BatchSampler(range(10), batch_size=3, drop_last=False)
    skipping = SkipBatchSampler(batch_sampler, 2)
    assert list(skipping) == [[6, 7, 8], [9]]
    assert len(skipping) == 2
    assert skipping.total_length == 4
    # A second pass skips again.
    assert list(skipping) == [[6, 7, 8], [9]]


def test_skip_batch_sampler_defaults_to_skipping_nothing():
    batch_sampler = BatchSampler(range(10), batch_size=3, drop_last=False)
    skipping = SkipBatchSampler(batch_sampler)
    assert list(skipping) == [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]]
    assert len(skipping) == 4
    assert skipping.total_length == 4


def test_skip_batch_sampler_that_skips_every_batch_is_empty():
    batch_sampler = BatchSampler(range(10), batch_size=3, drop_last=False)
    skipping = SkipBatchSampler(batch_sampler, skip_batches=4)
    assert list(skipping) == []
    assert len(skipping) == 0
    assert skipping.total_length == 4
    one_left = SkipBatchSampler(batch_sampler, skip_batches=3)
    assert list(one_left) == [[9]]
    assert len(one_left) == 1


# --- SkipDataLoader --------------------------------------------------------------------------


def test_skip_data_loader_skips_and_counts():
    dataloader = SkipDataLoader(list(range(10)), skip_batches=2, batch_size=3)
    assert isinstance(dataloader, DataLoader)
    assert isinstance(dataloader, SkipDataLoader)
    assert dataloader.batch_size == 3
    assert len(dataloader) == 2
    assert batches(dataloader) == [[6, 7, 8], [9]]
    # A second pass skips the same batches again.
    assert batches(dataloader) == [[6, 7, 8], [9]]


def test_skip_data_loader_defaults_to_every_batch():
    dataloader = SkipDataLoader(list(range(10)), batch_size=3)
    assert len(dataloader) == 4
    assert batches(dataloader) == [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]]


def test_skip_data_loader_over_an_iterable_dataset():
    dataloader = SkipDataLoader(Counting(7), skip_batches=1, batch_size=2)
    assert len(dataloader) == 3
    assert batches(dataloader) == [[2, 3], [4, 5], [6]]
    everything_skipped = SkipDataLoader(Counting(7), skip_batches=9, batch_size=2)
    assert batches(everything_skipped) == []


def test_skip_data_loader_registers_with_the_gradient_state_while_iterating():
    gradient_state = GradientState()
    dataloader = SkipDataLoader(list(range(10)), skip_batches=2, batch_size=3)
    assert gradient_state.in_dataloader is False
    iterator = iter(dataloader)
    assert next(iterator).tolist() == [6, 7, 8]
    assert gradient_state.in_dataloader is True
    assert gradient_state.active_dataloader == dataloader
    assert [batch.tolist() for batch in iterator] == [[9]]
    assert gradient_state.in_dataloader is False
    assert gradient_state.active_dataloader is None


def test_skip_data_loader_survives_pickling():
    dataloader = SkipDataLoader(list(range(10)), skip_batches=2, batch_size=3)
    reduced = dataloader.__reduce__()
    assert reduced[0] == SkipDataLoader
    restored = pickle.loads(pickle.dumps(dataloader))
    assert isinstance(restored, SkipDataLoader)
    assert isinstance(restored, DataLoader)
    assert restored.skip_batches == 2
    assert len(restored) == 2
    assert batches(restored) == [[6, 7, 8], [9]]


# --- skip_first_batches ----------------------------------------------------------------------


def test_skip_first_batches_of_a_plain_dataloader():
    dataloader = DataLoader(list(range(10)), batch_size=3)
    resumed = skip_first_batches(dataloader, num_batches=2)
    assert isinstance(resumed, DataLoader)
    assert isinstance(resumed.batch_sampler, SkipBatchSampler)
    assert len(resumed) == 2
    assert batches(resumed) == [[6, 7, 8], [9]]
    # The loader that was passed is left as it was.
    assert batches(dataloader) == [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]]


def test_skip_first_batches_defaults_to_skipping_nothing():
    dataloader = DataLoader(list(range(10)), batch_size=3)
    resumed = skip_first_batches(dataloader)
    assert len(resumed) == 4
    assert batches(resumed) == [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]]


def test_skip_first_batches_past_the_end_gives_nothing():
    dataloader = DataLoader(list(range(10)), batch_size=3)
    assert batches(skip_first_batches(dataloader, num_batches=4)) == []
    assert batches(skip_first_batches(dataloader, num_batches=3)) == [[9]]


def test_skip_first_batches_keeps_the_collate_function():
    def collate(samples):
        return torch.tensor(samples) * 10

    dataloader = DataLoader(list(range(6)), batch_size=2, collate_fn=collate)
    resumed = skip_first_batches(dataloader, num_batches=1)
    assert batches(resumed) == [[20, 30], [40, 50]]


def test_skip_first_batches_of_an_iterable_dataset_gives_a_skip_data_loader():
    dataloader = DataLoader(Counting(7), batch_size=2)
    resumed = skip_first_batches(dataloader, num_batches=2)
    assert isinstance(resumed, SkipDataLoader)
    assert batches(resumed) == [[4, 5], [6]]
    assert len(resumed) == 2

    dropping = skip_first_batches(DataLoader(Counting(7), batch_size=2, drop_last=True), num_batches=2)
    assert batches(dropping) == [[4, 5]]


def test_skip_first_batches_of_a_data_loader_shard():
    dataloader = DataLoaderShard(list(range(10)), batch_size=3)
    resumed = skip_first_batches(dataloader, num_batches=1)
    assert isinstance(resumed, DataLoaderShard)
    assert len(resumed) == 3
    seen = []
    for batch in resumed:
        seen.append((batch.tolist(), resumed.end_of_dataloader))
    assert seen == [([3, 4, 5], False), ([6, 7, 8], False), ([9], True)]
    assert resumed.total_batch_size == 3
    assert resumed.remainder == 1


def test_skip_first_batches_of_a_shard_over_an_iterable_dataset():
    dataloader = DataLoaderShard(Counting(7), batch_size=2)
    resumed = skip_first_batches(dataloader, num_batches=2)
    assert isinstance(resumed, DataLoaderShard)
    assert resumed.skip_batches == 2
    assert batches(resumed) == [[4, 5], [6]]
    assert resumed.end_of_dataloader is True


def test_skip_first_batches_of_a_dispatcher():
    dataloader = DataLoaderDispatcher(list(range(10)), batch_size=3)
    resumed = skip_first_batches(dataloader, num_batches=2)
    assert isinstance(resumed, DataLoaderDispatcher)
    assert resumed.split_batches is False
    assert batches(resumed) == [[6, 7, 8], [9]]
    assert resumed.end_of_dataloader is True

    iterable = DataLoaderDispatcher(Counting(7), batch_size=2, split_batches=True)
    resumed = skip_first_batches(iterable, num_batches=3)
    assert isinstance(resumed, DataLoaderDispatcher)
    assert resumed.split_batches is True
    assert resumed.skip_batches == 3
    assert batches(resumed) == [[6]]


def test_skip_first_batches_carries_the_iteration_over():
    for loader_class in (DataLoaderShard, DataLoaderDispatcher):
        dataloader = loader_class(list(range(8)), batch_size=4)
        assert batches(dataloader) == [[0, 1, 2, 3], [4, 5, 6, 7]]
        assert batches(dataloader) == [[0, 1, 2, 3], [4, 5, 6, 7]]
        assert dataloader.iteration == 2
        resumed = skip_first_batches(dataloader, num_batches=1)
        assert resumed.iteration == 2
        assert batches(resumed) == [[4, 5, 6, 7]]
        assert resumed.iteration == 3


def test_skip_first_batches_of_a_prepared_shard_keeps_its_share_of_the_batches():
    for process_index, expected in ((0, [[4, 5], [8, 9]]), (1, [[6, 7], [0, 1]])):
        prepared = prepare_data_loader(
            DataLoader(list(range(10)), batch_size=2), num_processes=2, process_index=process_index
        )
        resumed = skip_first_batches(prepared, num_batches=1)
        assert isinstance(resumed, DataLoaderShard)
        assert len(resumed) == 2
        assert batches(resumed) == expected
        assert resumed.total_batch_size == 4
        assert resumed.total_dataset_length == 10
