"""BatchSamplerShard: which batches each process sees, its length and the inputs it refuses."""

import pytest
from torch.utils.data import BatchSampler

from accelerate.data_loader import BatchSamplerShard


def make_shards(batch_sampler, num_processes, **kwargs):
    return [BatchSamplerShard(batch_sampler, num_processes, index, **kwargs) for index in range(num_processes)]


def test_defaults_are_one_process_that_sees_every_batch():
    batch_sampler = BatchSampler(range(5), batch_size=2, drop_last=False)
    shard = BatchSamplerShard(batch_sampler)
    assert shard.batch_size == 2
    assert shard.drop_last is False
    assert len(shard) == 3
    assert shard.total_length == 3
    # With even batches the last, short batch is completed from the start of the data.
    assert list(shard) == [[0, 1], [2, 3], [4, 0]]


def test_one_process_without_even_batches_keeps_the_short_batch():
    batch_sampler = BatchSampler(range(5), batch_size=2, drop_last=False)
    shard = BatchSamplerShard(batch_sampler, even_batches=False)
    assert list(shard) == [[0, 1], [2, 3], [4]]
    assert len(shard) == 3


def test_three_processes_loop_back_to_the_start_when_batches_run_out():
    # 5 batches for 3 processes: the sixth batch is taken from the beginning.
    batch_sampler = BatchSampler(range(10), batch_size=2, drop_last=False)
    shards = make_shards(batch_sampler, 3)
    assert [list(shard) for shard in shards] == [
        [[0, 1], [6, 7]],
        [[2, 3], [8, 9]],
        [[4, 5], [0, 1]],
    ]
    assert [len(shard) for shard in shards] == [2, 2, 2]
    assert [shard.total_length for shard in shards] == [5, 5, 5]


def test_three_processes_complete_a_short_last_batch_and_the_round():
    # 7 samples: batches [0,1] [2,3] [4,5] [6]; the short one is filled, then the round is.
    batch_sampler = BatchSampler(range(7), batch_size=2, drop_last=False)
    shards = make_shards(batch_sampler, 3)
    assert [list(shard) for shard in shards] == [
        [[0, 1], [6, 0]],
        [[2, 3], [1, 2]],
        [[4, 5], [3, 4]],
    ]
    assert [len(shard) for shard in shards] == [2, 2, 2]
    assert [shard.total_length for shard in shards] == [4, 4, 4]


def test_drop_last_stops_at_the_last_full_round():
    batch_sampler = BatchSampler(range(10), batch_size=2, drop_last=True)
    shards = make_shards(batch_sampler, 3)
    assert [shard.drop_last for shard in shards] == [True, True, True]
    assert [list(shard) for shard in shards] == [[[0, 1]], [[2, 3]], [[4, 5]]]
    assert [len(shard) for shard in shards] == [1, 1, 1]


def test_without_even_batches_lengths_depend_on_the_process_index():
    batch_sampler = BatchSampler(range(10), batch_size=2, drop_last=False)
    shards = make_shards(batch_sampler, 3, even_batches=False)
    assert [list(shard) for shard in shards] == [
        [[0, 1], [6, 7]],
        [[2, 3], [8, 9]],
        [[4, 5]],
    ]
    assert [len(shard) for shard in shards] == [2, 2, 1]

    batch_sampler = BatchSampler(range(7), batch_size=2, drop_last=False)
    shards = make_shards(batch_sampler, 3, even_batches=False)
    assert [list(shard) for shard in shards] == [[[0, 1], [6]], [[2, 3]], [[4, 5]]]
    assert [len(shard) for shard in shards] == [2, 1, 1]


def test_length_when_batches_are_a_round_multiple_of_processes():
    batch_sampler = BatchSampler(range(12), batch_size=2, drop_last=False)
    for even_batches in (True, False):
        shards = make_shards(batch_sampler, 3, even_batches=even_batches)
        assert [len(shard) for shard in shards] == [2, 2, 2]
        assert [list(shard) for shard in shards] == [
            [[0, 1], [6, 7]],
            [[2, 3], [8, 9]],
            [[4, 5], [10, 11]],
        ]


def test_split_batches_gives_each_process_a_slice_of_every_batch():
    batch_sampler = BatchSampler(range(14), batch_size=6, drop_last=False)
    shards = make_shards(batch_sampler, 3, split_batches=True)
    # The last batch [12, 13] is completed with [0, 1, 2, 3] before it is split.
    assert [list(shard) for shard in shards] == [
        [[0, 1], [6, 7], [12, 13]],
        [[2, 3], [8, 9], [0, 1]],
        [[4, 5], [10, 11], [2, 3]],
    ]
    # Splitting does not change the number of batches.
    assert [len(shard) for shard in shards] == [3, 3, 3]
    assert [shard.total_length for shard in shards] == [3, 3, 3]


def test_split_batches_with_drop_last_and_without_even_batches():
    dropped = make_shards(BatchSampler(range(14), batch_size=6, drop_last=True), 3, split_batches=True)
    assert [list(shard) for shard in dropped] == [
        [[0, 1], [6, 7]],
        [[2, 3], [8, 9]],
        [[4, 5], [10, 11]],
    ]
    assert [len(shard) for shard in dropped] == [2, 2, 2]

    uneven = make_shards(
        BatchSampler(range(14), batch_size=6, drop_last=False), 3, split_batches=True, even_batches=False
    )
    # Only the processes whose slice of the short batch holds something get a last batch.
    assert [list(shard) for shard in uneven] == [
        [[0, 1], [6, 7], [12, 13]],
        [[2, 3], [8, 9]],
        [[4, 5], [10, 11]],
    ]


def test_empty_sampler_yields_nothing():
    batch_sampler = BatchSampler(range(0), batch_size=2, drop_last=False)
    for split_batches in (False, True):
        shards = make_shards(batch_sampler, 2, split_batches=split_batches)
        assert [list(shard) for shard in shards] == [[], []]
        assert [len(shard) for shard in shards] == [0, 0]
        assert [shard.total_length for shard in shards] == [0, 0]


def test_data_smaller_than_one_batch_is_repeated_for_every_process():
    batch_sampler = BatchSampler(range(1), batch_size=2, drop_last=False)
    shards = make_shards(batch_sampler, 3)
    assert [list(shard) for shard in shards] == [[[0, 0]], [[0, 0]], [[0, 0]]]
    assert [len(shard) for shard in shards] == [1, 1, 1]


def test_iterating_twice_gives_the_same_batches():
    batch_sampler = BatchSampler(range(10), batch_size=2, drop_last=False)
    shard = BatchSamplerShard(batch_sampler, 2, 1)
    first = list(shard)
    second = list(shard)
    assert first == [[2, 3], [6, 7], [0, 1]]
    assert second == first
    assert len(shard) == 3


def test_batches_of_varying_size_from_a_plain_list():
    batches = [[0], [1, 2], [3, 4, 5], [6, 7]]
    shards = make_shards(batches, 3, even_batches=False)
    assert [shard.batch_size for shard in shards] == [None, None, None]
    assert [list(shard) for shard in shards] == [[[0], [6, 7]], [[1, 2]], [[3, 4, 5]]]
    assert [len(shard) for shard in shards] == [2, 1, 1]

    even = make_shards(batches, 3, even_batches=True)
    # Whole batches from the start fill the last round.
    assert [list(shard) for shard in even] == [[[0], [6, 7]], [[1, 2], [0]], [[3, 4, 5], [1, 2]]]
    assert [len(shard) for shard in even] == [2, 2, 2]


def test_split_batches_refuses_a_batch_size_that_is_not_a_multiple():
    batch_sampler = BatchSampler(range(8), batch_size=3, drop_last=False)
    with pytest.raises(ValueError) as error:
        BatchSamplerShard(batch_sampler, num_processes=2, split_batches=True)
    assert str(error.value) == (
        "To use `BatchSamplerShard` in `split_batches` mode, the batch size (3) "
        "needs to be a round multiple of the number of processes (2)."
    )
    # A multiple is accepted.
    accepted = BatchSamplerShard(BatchSampler(range(8), batch_size=4, drop_last=False), 2, 1, split_batches=True)
    assert list(accepted) == [[2, 3], [6, 7]]


def test_split_batches_refuses_a_sampler_without_batch_size():
    with pytest.raises(ValueError) as error:
        BatchSamplerShard([[0, 1], [2, 3]], num_processes=2, split_batches=True)
    assert str(error.value) == (
        "To use `BatchSamplerShard` in `split_batches` mode, the batch size (None) "
        "needs to be a round multiple of the number of processes (2)."
    )
