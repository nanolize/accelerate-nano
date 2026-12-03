"""DataLoaderDispatcher and prepare_data_loader, in one process on the CPU."""

import pickle

import pytest
import torch
from torch.utils.data import DataLoader, IterableDataset, SequentialSampler

from accelerate.data_loader import (
    BatchSamplerShard,
    DataLoaderDispatcher,
    DataLoaderShard,
    DataLoaderStateMixin,
    IterableDatasetShard,
    SeedableRandomSampler,
    prepare_data_loader,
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


def batches(dataloader):
    return [batch.tolist() for batch in dataloader]


# --- DataLoaderDispatcher --------------------------------------------------------------------


def test_dispatcher_is_a_dataloader_with_state():
    dataloader = DataLoaderDispatcher(list(range(10)), batch_size=4)
    assert isinstance(dataloader, DataLoaderDispatcher)
    assert isinstance(dataloader, DataLoader)
    assert isinstance(dataloader, DataLoaderStateMixin)
    assert len(dataloader) == 3
    assert dataloader.total_dataset_length == 10
    assert dataloader.split_batches is False
    assert dataloader.skip_batches == 0
    assert dataloader.iteration == 0
    assert dataloader.end_of_dataloader is False
    assert dataloader.remainder == -1


def test_dispatcher_marks_the_last_batch_on_every_pass():
    gradient_state = GradientState()
    dataloader = DataLoaderDispatcher(list(range(10)), batch_size=4)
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
                )
            )
        # The remainder is known once the last batch, of 2 samples, was fetched.
        assert seen == [
            ([0, 1, 2, 3], False, -1, True, False),
            ([4, 5, 6, 7], False, -1, True, False),
            ([8, 9], True, 2, True, True),
        ]
        assert dataloader.iteration == expected_iteration
        assert dataloader.end_of_dataloader is True
        assert gradient_state.in_dataloader is False


def test_dispatcher_skip_batches_and_split_batches():
    dataloader = DataLoaderDispatcher(list(range(10)), batch_size=4, split_batches=True, skip_batches=1)
    assert dataloader.split_batches is True
    assert len(dataloader) == 3
    assert batches(dataloader) == [[4, 5, 6, 7], [8, 9]]
    assert dataloader.remainder == 2
    assert batches(dataloader) == [[4, 5, 6, 7], [8, 9]]


def test_dispatcher_over_an_iterable_dataset():
    dataloader = DataLoaderDispatcher(Counting(5), batch_size=2)
    assert len(dataloader) == 3
    seen = [(batch.tolist(), dataloader.end_of_dataloader) for batch in dataloader]
    assert seen == [([0, 1], False), ([2, 3], False), ([4], True)]
    assert dataloader.total_dataset_length == 5


def test_dispatcher_batches_of_dictionaries():
    samples = [{"a": torch.tensor([index]), "b": index} for index in range(5)]
    dataloader = DataLoaderDispatcher(samples, batch_size=2)
    seen = [{key: value.tolist() for key, value in batch.items()} for batch in dataloader]
    assert seen == [
        {"a": [[0], [1]], "b": [0, 1]},
        {"a": [[2], [3]], "b": [2, 3]},
        {"a": [[4]], "b": [4]},
    ]


def test_dispatcher_calls_the_slice_function_it_is_given():
    calls = []

    def slice_fn(batch, tensor_slice, process_index=0, num_processes=1):
        calls.append((tensor_slice.start, tensor_slice.stop, process_index, num_processes))
        return batch[tensor_slice]

    dataloader = DataLoaderDispatcher(list(range(6)), batch_size=4, slice_fn=slice_fn)
    assert batches(dataloader) == [[0, 1, 2, 3], [4, 5]]
    # First the start of the first batch is kept, then each batch is sliced for this process.
    assert calls == [(0, 1, 0, 1), (0, 4, 0, 1), (0, 2, 0, 1)]


def test_dispatcher_total_batch_size_over_a_dataset_shard():
    shard = IterableDatasetShard(Counting(10), batch_size=2, num_processes=2)
    whole = DataLoaderDispatcher(shard, batch_size=2)
    assert whole.total_batch_size == 4
    assert whole.total_dataset_length == 6
    assert batches(whole) == [[0, 1], [4, 5], [8, 9]]
    split = DataLoaderDispatcher(shard, batch_size=2, split_batches=True)
    assert split.total_batch_size == 2


def test_dispatcher_set_epoch_and_iteration():
    sampler = SeedableRandomSampler(range(8), data_seed=5)
    dataloader = DataLoaderDispatcher(list(range(8)), sampler=sampler, batch_size=4)
    first = batches(dataloader)
    reference = SeedableRandomSampler(range(8), data_seed=5)
    expected = list(reference)
    assert first == [expected[:4], expected[4:]]
    assert (sampler.epoch, dataloader.iteration) == (1, 1)
    dataloader.set_epoch(4)
    assert (sampler.epoch, dataloader.iteration) == (4, 4)
    dataloader.set_epoch(0)
    assert batches(dataloader) == first

    dataset = EpochAware(4)
    over_dataset = DataLoaderDispatcher(dataset, batch_size=2)
    over_dataset.set_epoch(3)
    assert dataset.seen_epochs == [3]
    assert over_dataset.iteration == 3
    assert batches(over_dataset) == [[0, 1], [2, 3]]
    assert dataset.seen_epochs == [3, 3]
    assert over_dataset.iteration == 4


def test_dispatcher_get_sampler_and_set_sampler():
    dataloader = DataLoaderDispatcher(list(range(6)), batch_size=4)
    assert isinstance(dataloader.get_sampler(), SequentialSampler)
    assert dataloader.get_sampler() == dataloader.sampler
    replacement = SequentialSampler(range(3))
    dataloader.set_sampler(replacement)
    assert dataloader.get_sampler() == replacement
    assert batches(dataloader) == [[0, 1, 2]]


def test_dispatcher_survives_pickling():
    dataloader = DataLoaderDispatcher(list(range(6)), batch_size=4, split_batches=True)
    assert dataloader.__reduce__()[0] == DataLoaderDispatcher
    restored = pickle.loads(pickle.dumps(dataloader))
    assert isinstance(restored, DataLoaderDispatcher)
    assert isinstance(restored, DataLoader)
    assert restored.split_batches is True
    assert len(restored) == 2
    assert batches(restored) == [[0, 1, 2, 3], [4, 5]]


# --- prepare_data_loader ---------------------------------------------------------------------


def test_prepare_in_one_process_keeps_every_batch():
    prepared = prepare_data_loader(DataLoader(list(range(10)), batch_size=4))
    assert isinstance(prepared, DataLoaderShard)
    assert isinstance(prepared, DataLoader)
    assert not isinstance(prepared.batch_sampler, BatchSamplerShard)
    assert len(prepared) == 3
    assert prepared.device is None
    assert prepared.total_batch_size == 4
    assert prepared.total_dataset_length == 10
    seen = [(batch.tolist(), prepared.end_of_dataloader) for batch in prepared]
    assert seen == [([0, 1, 2, 3], False), ([4, 5, 6, 7], False), ([8, 9], True)]
    assert prepared.remainder == 2


def test_prepare_for_two_processes_shards_the_batches():
    expected = {0: [[0, 1], [4, 5], [8, 9]], 1: [[2, 3], [6, 7], [0, 1]]}
    for process_index in (0, 1):
        prepared = prepare_data_loader(
            DataLoader(list(range(10)), batch_size=2), num_processes=2, process_index=process_index
        )
        assert isinstance(prepared, DataLoaderShard)
        assert isinstance(prepared.batch_sampler, BatchSamplerShard)
        assert len(prepared) == 3
        assert prepared.total_batch_size == 4
        assert batches(prepared) == expected[process_index]
        assert prepared.remainder == 2


def test_prepare_without_even_batches_and_with_drop_last():
    uneven = prepare_data_loader(
        DataLoader(list(range(10)), batch_size=2), num_processes=2, process_index=1, even_batches=False
    )
    assert len(uneven) == 2
    assert batches(uneven) == [[2, 3], [6, 7]]

    dropping = prepare_data_loader(
        DataLoader(list(range(10)), batch_size=2, drop_last=True), num_processes=2, process_index=1
    )
    assert len(dropping) == 2
    assert batches(dropping) == [[2, 3], [6, 7]]
    assert dropping.remainder == -1


def test_prepare_with_split_batches():
    expected = {0: [[0, 1], [4, 5], [8, 9]], 1: [[2, 3], [6, 7], [0, 1]]}
    for process_index in (0, 1):
        prepared = prepare_data_loader(
            DataLoader(list(range(10)), batch_size=4),
            num_processes=2,
            process_index=process_index,
            split_batches=True,
        )
        assert prepared.total_batch_size == 4
        assert len(prepared) == 3
        assert batches(prepared) == expected[process_index]


def test_prepare_refuses_split_batches_with_a_batch_size_that_is_not_a_multiple():
    with pytest.raises(ValueError) as error:
        prepare_data_loader(DataLoader(list(range(10)), batch_size=3), num_processes=2, split_batches=True)
    assert str(error.value) == (
        "To use a `DataLoader` in `split_batches` mode, the batch size (3) "
        "needs to be a round multiple of the number of processes (2)."
    )


def test_prepare_refuses_split_batches_without_any_batch_size():
    dataloader = DataLoader(list(range(4)), batch_sampler=[[0, 1], [2, 3]])
    with pytest.raises(ValueError) as error:
        prepare_data_loader(dataloader, num_processes=2, split_batches=True)
    assert str(error.value).startswith(
        "In order to use `split_batches==True` you must have a `batch_size` attribute either in the passed "
        "`dataloader` or `dataloader.batch_sampler` objects, and it has to return a natural number. "
        "Your `dataloader.batch_size` is None and `dataloader.batch_sampler` "
    )
    assert str(error.value).endswith("does not have the `batch_size` attribute set.")


def test_prepare_refuses_dispatch_without_put_on_device():
    with pytest.raises(ValueError) as error:
        prepare_data_loader(DataLoader(list(range(10)), batch_size=4), dispatch_batches=True)
    assert str(error.value) == "Using `dispatch_batches=True` requires `put_on_device=True`."


def test_prepare_with_dispatch_batches_gives_a_dispatcher():
    prepared = prepare_data_loader(
        DataLoader(list(range(10)), batch_size=4),
        device=torch.device("cpu"),
        put_on_device=True,
        dispatch_batches=True,
    )
    assert isinstance(prepared, DataLoaderDispatcher)
    assert len(prepared) == 3
    seen = [(batch.tolist(), prepared.end_of_dataloader) for batch in prepared]
    assert seen == [([0, 1, 2, 3], False), ([4, 5, 6, 7], False), ([8, 9], True)]


def test_prepare_dispatches_an_iterable_dataset_only_when_batches_go_on_a_device():
    cpu = torch.device("cpu")
    dispatched = prepare_data_loader(DataLoader(Counting(5), batch_size=2), device=cpu, put_on_device=True)
    assert isinstance(dispatched, DataLoaderDispatcher)
    assert batches(dispatched) == [[0, 1], [2, 3], [4]]

    kept = prepare_data_loader(DataLoader(Counting(5), batch_size=2), device=cpu)
    assert isinstance(kept, DataLoaderShard)
    assert kept.device is None
    assert batches(kept) == [[0, 1], [2, 3], [4]]

    # A map-style dataset is not dispatched by default.
    on_device = prepare_data_loader(DataLoader(list(range(5)), batch_size=2), device=cpu, put_on_device=True)
    assert isinstance(on_device, DataLoaderShard)
    assert on_device.device == cpu
    assert [batch.device for batch in on_device] == [cpu, cpu, cpu]


def test_prepare_shards_an_iterable_dataset_between_processes():
    expected = {0: [[0, 1], [4, 5], [8, 9]], 1: [[2, 3], [6, 7], [0, 1]]}
    for process_index in (0, 1):
        prepared = prepare_data_loader(
            DataLoader(Counting(10), batch_size=2), num_processes=2, process_index=process_index
        )
        assert isinstance(prepared, DataLoaderShard)
        assert isinstance(prepared.dataset, IterableDatasetShard)
        assert batches(prepared) == expected[process_index]

    split = prepare_data_loader(
        DataLoader(Counting(10), batch_size=4), num_processes=2, process_index=1, split_batches=True
    )
    assert split.batch_size == 2
    assert batches(split) == [[2, 3], [6, 7], [0, 1]]


def test_prepare_keeps_the_collate_function():
    def collate(samples):
        return torch.tensor(samples) * 10

    prepared = prepare_data_loader(
        DataLoader(list(range(8)), batch_size=2, collate_fn=collate), num_processes=2, process_index=1
    )
    assert batches(prepared) == [[20, 30], [60, 70]]


def test_prepare_with_a_seedable_sampler_is_reproducible():
    def prepared_loader(num_processes, process_index):
        return prepare_data_loader(
            DataLoader(list(range(8)), batch_size=2, shuffle=True),
            num_processes=num_processes,
            process_index=process_index,
            use_seedable_sampler=True,
            data_seed=5,
        )

    reference = SeedableRandomSampler(range(8), data_seed=5)
    epoch_0 = list(reference)
    epoch_1 = list(reference)
    assert epoch_0 != epoch_1

    single = prepared_loader(1, 0)
    assert isinstance(single.get_sampler(), SeedableRandomSampler)
    assert batches(single) == [epoch_0[0:2], epoch_0[2:4], epoch_0[4:6], epoch_0[6:8]]
    assert batches(single) == [epoch_1[0:2], epoch_1[2:4], epoch_1[4:6], epoch_1[6:8]]

    # Two processes draw the same order and take alternate batches of it.
    first = prepared_loader(2, 0)
    second = prepared_loader(2, 1)
    assert isinstance(first.get_sampler(), SeedableRandomSampler)
    assert batches(first) == [epoch_0[0:2], epoch_0[4:6]]
    assert batches(second) == [epoch_0[2:4], epoch_0[6:8]]
    assert batches(first) == [epoch_1[0:2], epoch_1[4:6]]
    assert batches(second) == [epoch_1[2:4], epoch_1[6:8]]


def test_prepare_drops_the_generator_rng_type_when_there_is_no_generator_to_synchronize():
    rng_types = ["generator"]
    prepared = prepare_data_loader(DataLoader(list(range(4)), batch_size=2), rng_types=rng_types)
    assert rng_types == []
    assert prepared.rng_types == []
    assert batches(prepared) == [[0, 1], [2, 3]]
