"""IterableDatasetShard: the samples each process sees, its length, set_epoch and what it refuses."""

import pytest
import torch
from torch.utils.data import IterableDataset

from accelerate.data_loader import IterableDatasetShard


class Counting(IterableDataset):
    def __init__(self, length):
        self.length = length

    def __iter__(self):
        return iter(range(self.length))

    def __len__(self):
        return self.length


class Unsized(IterableDataset):
    def __iter__(self):
        return iter(range(3))


class EpochAware(Counting):
    def __init__(self, length):
        super().__init__(length)
        self.seen_epochs = []

    def set_epoch(self, epoch):
        self.seen_epochs.append(epoch)


class Shuffled(IterableDataset):
    """Yields a permutation drawn from its own generator, which the shard seeds with the epoch."""

    def __init__(self, length):
        self.length = length
        self.generator = torch.Generator()

    def __iter__(self):
        return iter(torch.randperm(self.length, generator=self.generator).tolist())


def make_shards(length, num_processes, **kwargs):
    return [
        IterableDatasetShard(Counting(length), num_processes=num_processes, process_index=index, **kwargs)
        for index in range(num_processes)
    ]


def test_defaults_pass_every_sample_through():
    shard = IterableDatasetShard(Counting(5))
    assert list(shard) == [0, 1, 2, 3, 4]
    assert len(shard) == 5


def test_two_processes_take_alternate_batches_and_loop_back():
    shards = make_shards(10, 2, batch_size=2)
    # Real batches of 4: [0..3] [4..7] and [8, 9] completed with [0, 1].
    assert [list(shard) for shard in shards] == [[0, 1, 4, 5, 8, 9], [2, 3, 6, 7, 0, 1]]
    assert [len(shard) for shard in shards] == [6, 6]


def test_drop_last_drops_the_incomplete_round():
    shards = make_shards(10, 2, batch_size=2, drop_last=True)
    assert [list(shard) for shard in shards] == [[0, 1, 4, 5], [2, 3, 6, 7]]
    assert [len(shard) for shard in shards] == [4, 4]


def test_split_batches_slices_each_batch_between_processes():
    shards = make_shards(10, 2, batch_size=4, split_batches=True)
    assert [list(shard) for shard in shards] == [[0, 1, 4, 5, 8, 9], [2, 3, 6, 7, 0, 1]]

    dropped = make_shards(10, 2, batch_size=4, split_batches=True, drop_last=True)
    assert [list(shard) for shard in dropped] == [[0, 1, 4, 5], [2, 3, 6, 7]]
    assert [len(shard) for shard in dropped] == [4, 4]


def test_three_processes():
    exact = make_shards(12, 3, batch_size=2)
    assert [list(shard) for shard in exact] == [[0, 1, 6, 7], [2, 3, 8, 9], [4, 5, 10, 11]]
    assert [len(shard) for shard in exact] == [4, 4, 4]

    looped = make_shards(7, 3, batch_size=2)
    assert [list(shard) for shard in looped] == [[0, 1, 6, 0], [2, 3, 1, 2], [4, 5, 3, 4]]
    assert [len(shard) for shard in looped] == [4, 4, 4]


def test_data_smaller_than_one_round_is_repeated():
    shards = make_shards(3, 2, batch_size=4)
    assert [list(shard) for shard in shards] == [[0, 1, 2, 0], [1, 2, 0, 1]]
    assert [len(shard) for shard in shards] == [4, 4]

    dropped = make_shards(3, 2, batch_size=4, drop_last=True)
    assert [list(shard) for shard in dropped] == [[], []]
    assert [len(shard) for shard in dropped] == [0, 0]


def test_empty_dataset_yields_nothing():
    shards = make_shards(0, 2, batch_size=4)
    assert [list(shard) for shard in shards] == [[], []]
    assert [len(shard) for shard in shards] == [0, 0]


def test_iterating_twice_gives_the_same_samples():
    shard = IterableDatasetShard(Counting(10), batch_size=2, num_processes=2, process_index=1)
    assert list(shard) == [2, 3, 6, 7, 0, 1]
    assert list(shard) == [2, 3, 6, 7, 0, 1]


def test_length_of_an_unsized_dataset_raises_the_datasets_error():
    shard = IterableDatasetShard(Unsized(), batch_size=3)
    assert list(shard) == [0, 1, 2]
    with pytest.raises(TypeError):
        len(shard)


def test_split_batches_refuses_a_batch_size_that_is_not_a_multiple():
    with pytest.raises(ValueError) as error:
        IterableDatasetShard(Counting(4), batch_size=3, num_processes=2, split_batches=True)
    assert str(error.value) == (
        "To use `IterableDatasetShard` in `split_batches` mode, the batch size (3) "
        "needs to be a round multiple of the number of processes (2)."
    )
    # Without split_batches the same sizes are accepted.
    shard = IterableDatasetShard(Counting(6), batch_size=3, num_processes=2, process_index=1)
    assert list(shard) == [3, 4, 5]


def test_set_epoch_is_kept_and_forwarded_to_the_dataset():
    dataset = EpochAware(4)
    shard = IterableDatasetShard(dataset, batch_size=2)
    shard.set_epoch(3)
    assert dataset.seen_epochs == [3]
    shard.set_epoch(5)
    assert dataset.seen_epochs == [3, 5]
    # Iterating does not call set_epoch by itself.
    assert list(shard) == [0, 1, 2, 3]
    assert dataset.seen_epochs == [3, 5]


def test_generator_of_the_dataset_is_seeded_with_the_epoch():
    dataset = Shuffled(8)
    shards = [
        IterableDatasetShard(dataset, batch_size=2, num_processes=2, process_index=index) for index in range(2)
    ]
    for epoch in (0, 4):
        expected = torch.randperm(8, generator=torch.Generator().manual_seed(epoch)).tolist()
        for shard in shards:
            shard.set_epoch(epoch)
        # Both shards see the same permutation, each its own batches of it.
        assert list(shards[0]) == expected[0:2] + expected[4:6]
        assert list(shards[1]) == expected[2:4] + expected[6:8]
        # The seed is set again on each iteration, so a second pass repeats the first.
        assert list(shards[0]) == expected[0:2] + expected[4:6]
