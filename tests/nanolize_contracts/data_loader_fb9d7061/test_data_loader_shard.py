"""DataLoaderShard and the state that DataLoaderStateMixin keeps while a loader is iterated."""

import pickle

import pytest
import torch
from torch.utils.data import BatchSampler, DataLoader, IterableDataset, RandomSampler, SequentialSampler

from accelerate.data_loader import (
    BatchSamplerShard,
    DataLoaderShard,
    DataLoaderStateMixin,
    IterableDatasetShard,
    SeedableRandomSampler,
    SkipBatchSampler,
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


class EpochAware(Counting):
    def __init__(self, length):
        super().__init__(length)
        self.seen_epochs = []

    def set_epoch(self, epoch):
        self.seen_epochs.append(epoch)


class WithTotalLength:
    total_length = 99

    def __len__(self):
        return 4

    def __getitem__(self, index):
        return index


def batches(dataloader):
    return [batch.tolist() for batch in dataloader]


def test_shard_is_a_dataloader_with_state():
    dataloader = DataLoaderShard(list(range(10)), batch_size=4)
    assert isinstance(dataloader, DataLoaderShard)
    assert isinstance(dataloader, DataLoader)
    assert isinstance(dataloader, DataLoaderStateMixin)
    assert dataloader.batch_size == 4
    assert len(dataloader) == 3
    assert dataloader.device is None
    assert dataloader.rng_types is None
    assert dataloader.skip_batches == 0
    assert dataloader.iteration == 0
    assert dataloader.end_of_dataloader is False
    assert dataloader.remainder == -1
    assert dataloader.total_batch_size == 4
    assert dataloader.total_dataset_length == 10


def test_iteration_marks_the_last_batch_and_the_remainder():
    gradient_state = GradientState()
    dataloader = DataLoaderShard(list(range(10)), batch_size=4)
    for expected_iteration in (1, 2):
        seen = []
        for batch in dataloader:
            seen.append(
                (
                    batch.tolist(),
                    dataloader.end_of_dataloader,
                    dataloader.remainder,
                    gradient_state.in_dataloader,
                    gradient_state.end_of_dataloader,
                    gradient_state.remainder,
                )
            )
        # 10 samples in batches of 4: the last batch holds the remainder of 2.
        assert seen == [
            ([0, 1, 2, 3], False, 2, True, False, 2),
            ([4, 5, 6, 7], False, 2, True, False, 2),
            ([8, 9], True, 2, True, True, 2),
        ]
        assert dataloader.iteration == expected_iteration
        # After the pass the loader keeps its state, the gradient state lets go of the loader.
        assert dataloader.end_of_dataloader is True
        assert dataloader.remainder == 2
        assert gradient_state.in_dataloader is False
        assert gradient_state.active_dataloader is None
        assert gradient_state.end_of_dataloader is False
        assert gradient_state.remainder == -1


def test_a_new_pass_resets_end_of_dataloader():
    dataloader = DataLoaderShard(list(range(10)), batch_size=4)
    assert batches(dataloader) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    assert dataloader.end_of_dataloader is True
    iterator = iter(dataloader)
    assert next(iterator).tolist() == [0, 1, 2, 3]
    assert dataloader.end_of_dataloader is False
    assert GradientState().active_dataloader == dataloader
    assert [batch.tolist() for batch in iterator] == [[4, 5, 6, 7], [8, 9]]
    assert dataloader.end_of_dataloader is True


def test_reset_begin_and_end():
    gradient_state = GradientState()
    dataloader = DataLoaderShard(list(range(10)), batch_size=4)
    assert batches(dataloader) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    dataloader.reset()
    assert dataloader.end_of_dataloader is False
    assert dataloader.remainder == -1

    dataloader.begin()
    assert dataloader.end_of_dataloader is False
    assert dataloader.remainder == 2
    assert gradient_state.in_dataloader is True
    assert gradient_state.active_dataloader == dataloader
    assert gradient_state.remainder == 2
    assert len(gradient_state.dataloader_references) == 2

    dataloader.end()
    assert gradient_state.in_dataloader is False
    assert gradient_state.active_dataloader is None
    assert gradient_state.dataloader_references == [None]
    assert gradient_state.remainder == -1
    # end() leaves the loader's own state alone.
    assert dataloader.remainder == 2


def test_begin_leaves_the_remainder_unset_when_the_last_batch_is_dropped():
    dataloader = DataLoaderShard(list(range(10)), batch_size=4, **{"_drop_last": True})
    dataloader.begin()
    assert dataloader.remainder == -1
    dataloader.end()
    assert batches(dataloader) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    assert dataloader.remainder == -1
    assert dataloader.end_of_dataloader is True


def test_nested_loaders_make_the_inner_one_active():
    gradient_state = GradientState()
    outer = DataLoaderShard(list(range(4)), batch_size=2)
    inner = DataLoaderShard(list(range(3)), batch_size=2)
    seen = []
    for outer_batch in outer:
        for inner_batch in inner:
            seen.append(
                (
                    outer_batch.tolist(),
                    inner_batch.tolist(),
                    gradient_state.active_dataloader == inner,
                    len(gradient_state.dataloader_references),
                    gradient_state.remainder,
                    gradient_state.end_of_dataloader,
                )
            )
        seen.append(
            (
                outer_batch.tolist(),
                None,
                gradient_state.active_dataloader == outer,
                len(gradient_state.dataloader_references),
                gradient_state.remainder,
                gradient_state.end_of_dataloader,
            )
        )
    assert seen == [
        ([0, 1], [0, 1], True, 3, 1, False),
        ([0, 1], [2], True, 3, 1, True),
        ([0, 1], None, True, 2, 0, False),
        ([2, 3], [0, 1], True, 3, 1, False),
        ([2, 3], [2], True, 3, 1, True),
        ([2, 3], None, True, 2, 0, True),
    ]
    assert gradient_state.in_dataloader is False


def test_skip_batches_drops_the_first_batches_of_every_pass():
    dataloader = DataLoaderShard(list(range(10)), batch_size=4, skip_batches=1)
    assert len(dataloader) == 3
    assert batches(dataloader) == [[4, 5, 6, 7], [8, 9]]
    assert dataloader.end_of_dataloader is True
    assert batches(dataloader) == [[4, 5, 6, 7], [8, 9]]
    assert dataloader.iteration == 2

    all_skipped = DataLoaderShard(list(range(3)), batch_size=4, skip_batches=5)
    assert batches(all_skipped) == []
    assert all_skipped.end_of_dataloader is True
    assert all_skipped.iteration == 1


def test_empty_dataset_yields_nothing_and_releases_the_gradient_state():
    dataloader = DataLoaderShard([], batch_size=4)
    assert list(dataloader) == []
    assert dataloader.end_of_dataloader is False
    assert dataloader.remainder == 0
    assert GradientState().in_dataloader is False


def test_single_batch_is_the_last_batch():
    dataloader = DataLoaderShard(list(range(3)), batch_size=4)
    seen = [(batch.tolist(), dataloader.end_of_dataloader) for batch in dataloader]
    assert seen == [([0, 1, 2], True)]
    assert dataloader.remainder == 3


def test_device_moves_the_batches():
    cpu = torch.device("cpu")
    dataloader = DataLoaderShard([{"x": float(i), "label": str(i)} for i in range(3)], batch_size=2, device=cpu)
    assert dataloader.device == cpu
    seen = list(dataloader)
    assert [batch["x"].device for batch in seen] == [cpu, cpu]
    assert [batch["x"].tolist() for batch in seen] == [[0.0, 1.0], [2.0]]
    # What is no tensor passes through unchanged.
    assert [batch["label"] for batch in seen] == [["0", "1"], ["2"]]


def test_total_batch_size_counts_every_process():
    plain = BatchSampler(range(10), batch_size=2, drop_last=False)
    whole = DataLoaderShard(list(range(10)), batch_sampler=BatchSamplerShard(plain, 2, 0))
    assert whole.total_batch_size == 4
    assert len(whole) == 3
    assert batches(whole) == [[0, 1], [4, 5], [8, 9]]
    assert whole.remainder == 2

    split = DataLoaderShard(list(range(10)), batch_sampler=BatchSamplerShard(plain, 2, 1, split_batches=True))
    assert split.total_batch_size == 2
    assert len(split) == 5
    assert batches(split) == [[1], [3], [5], [7], [9]]
    assert split.remainder == 0

    # A SkipBatchSampler around the shard is looked through.
    skipping = DataLoaderShard(
        list(range(10)), batch_sampler=SkipBatchSampler(BatchSamplerShard(plain, 2, 0), skip_batches=1)
    )
    assert skipping.total_batch_size == 4
    assert batches(skipping) == [[4, 5], [8, 9]]


def test_total_batch_size_when_the_sampler_is_a_batch_sampler():
    batch_sampler = BatchSampler(SequentialSampler(range(10)), batch_size=4, drop_last=False)
    dataloader = DataLoaderShard(torch.arange(10), sampler=batch_sampler, batch_size=None)
    assert dataloader.total_batch_size == 4
    assert batches(dataloader) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]


def test_total_dataset_length():
    assert DataLoaderShard(list(range(7)), batch_size=2).total_dataset_length == 7
    # A dataset that knows its total length across processes says so itself.
    with_total = DataLoaderShard(WithTotalLength(), batch_size=2)
    assert with_total.total_dataset_length == 99
    assert batches(with_total) == [[0, 1], [2, 3]]
    shard = IterableDatasetShard(Counting(10), batch_size=2, num_processes=2)
    over_shard = DataLoaderShard(shard, batch_size=2)
    assert over_shard.total_dataset_length == 6
    assert batches(over_shard) == [[0, 1], [4, 5], [8, 9]]


def test_get_sampler_and_set_sampler():
    dataloader = DataLoaderShard(list(range(10)), batch_size=4)
    assert isinstance(dataloader.get_sampler(), SequentialSampler)
    assert dataloader.get_sampler() == dataloader.sampler

    shuffled = DataLoaderShard(list(range(10)), batch_size=4, shuffle=True)
    assert isinstance(shuffled.get_sampler(), RandomSampler)

    replacement = SequentialSampler(range(4))
    dataloader.set_sampler(replacement)
    assert dataloader.get_sampler() == replacement
    assert batches(dataloader) == [[0, 1, 2, 3]]


def test_set_sampler_reaches_under_a_batch_sampler_shard():
    plain = BatchSampler(SequentialSampler(range(8)), batch_size=2, drop_last=False)
    dataloader = DataLoaderShard(list(range(8)), batch_sampler=BatchSamplerShard(plain, 2, 1))
    assert batches(dataloader) == [[2, 3], [6, 7]]
    replacement = SequentialSampler(range(4))
    dataloader.set_sampler(replacement)
    assert dataloader.get_sampler() == replacement
    assert batches(dataloader) == [[2, 3]]


def test_get_and_set_sampler_when_the_sampler_is_a_batch_sampler():
    inner = SequentialSampler(range(10))
    batch_sampler = BatchSampler(inner, batch_size=4, drop_last=False)
    dataloader = DataLoaderShard(torch.arange(10), sampler=batch_sampler, batch_size=None)
    assert dataloader.get_sampler() == inner
    replacement = SequentialSampler(range(5))
    dataloader.set_sampler(replacement)
    assert dataloader.get_sampler() == replacement
    assert batches(dataloader) == [[0, 1, 2, 3], [4]]


def test_each_pass_sets_the_epoch_of_a_seedable_sampler():
    sampler = SeedableRandomSampler(range(8), data_seed=5)
    dataloader = DataLoaderShard(list(range(8)), sampler=sampler, batch_size=4)
    first = batches(dataloader)
    assert sorted(first[0] + first[1]) == list(range(8))
    assert (sampler.epoch, dataloader.iteration) == (1, 1)
    second = batches(dataloader)
    assert second != first
    assert (sampler.epoch, dataloader.iteration) == (2, 2)

    # Going back to epoch 0 replays the first pass.
    dataloader.set_epoch(0)
    assert (sampler.epoch, dataloader.iteration) == (0, 0)
    assert batches(dataloader) == first
    assert (sampler.epoch, dataloader.iteration) == (1, 1)

    dataloader.set_epoch(5)
    assert (sampler.epoch, dataloader.iteration) == (5, 5)
    same_seed = SeedableRandomSampler(range(8), data_seed=5)
    same_seed.set_epoch(5)
    expected = list(same_seed)
    assert batches(dataloader) == [expected[:4], expected[4:]]


def test_set_epoch_reaches_a_dataset_that_has_set_epoch():
    dataset = EpochAware(4)
    dataloader = DataLoaderShard(dataset, batch_size=2)
    dataloader.set_epoch(3)
    assert dataset.seen_epochs == [3]
    assert dataloader.iteration == 3
    assert batches(dataloader) == [[0, 1], [2, 3]]
    # The pass announced its epoch, then counted one on.
    assert dataset.seen_epochs == [3, 3]
    assert dataloader.iteration == 4
    assert batches(dataloader) == [[0, 1], [2, 3]]
    assert dataset.seen_epochs == [3, 3, 4]


def test_iteration_argument_is_the_first_epoch():
    sampler = SeedableRandomSampler(range(8), data_seed=5)
    dataloader = DataLoaderShard(list(range(8)), sampler=sampler, batch_size=4, iteration=2)
    assert dataloader.iteration == 2
    reference = SeedableRandomSampler(range(8), data_seed=5)
    reference.set_epoch(2)
    expected = list(reference)
    assert batches(dataloader) == [expected[:4], expected[4:]]
    assert dataloader.iteration == 3
    assert sampler.epoch == 3


def test_shard_survives_pickling():
    dataloader = DataLoaderShard(list(range(10)), batch_size=4, skip_batches=1)
    assert dataloader.__reduce__()[0] == DataLoaderShard
    restored = pickle.loads(pickle.dumps(dataloader))
    assert isinstance(restored, DataLoaderShard)
    assert isinstance(restored, DataLoader)
    assert restored.skip_batches == 1
    assert restored.batch_size == 4
    assert restored.iteration == 0
    assert batches(restored) == [[4, 5, 6, 7], [8, 9]]
    assert restored.end_of_dataloader is True
    assert restored.iteration == 1
    # The original was not iterated by that.
    assert dataloader.iteration == 0


def test_adjust_state_dict_for_prefetch_changes_nothing():
    pytest.importorskip("torchdata.stateful_dataloader")
    dataloader = DataLoaderShard(list(range(10)), batch_size=4, use_stateful_dataloader=True)
    iterator = iter(dataloader)
    assert next(iterator).tolist() == [0, 1, 2, 3]
    before = pickle.loads(pickle.dumps(dataloader.state_dict()))
    assert dataloader.adjust_state_dict_for_prefetch() is None
    assert dataloader.state_dict() == before
    assert [batch.tolist() for batch in iterator] == [[4, 5, 6, 7], [8, 9]]


def test_subclasses_of_the_mixin_start_with_a_clean_state():
    class Tracked(DataLoaderStateMixin):
        def finish(self, remainder):
            self.end_of_dataloader = True
            self.remainder = remainder

    assert Tracked.end_of_dataloader is False
    assert Tracked.remainder == -1
    tracked = Tracked()
    assert tracked.end_of_dataloader is False
    assert tracked.remainder == -1
    tracked.finish(3)
    assert tracked.end_of_dataloader is True
    assert tracked.remainder == 3
    tracked.reset()
    assert tracked.end_of_dataloader is False
    assert tracked.remainder == -1
    # The class itself was not touched by its instance.
    assert Tracked.remainder == -1
