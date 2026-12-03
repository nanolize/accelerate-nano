# Copyright 2022 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest

from accelerate.utils.memory import find_executable_batch_size


ZERO_MESSAGE = "No executable batch size found, reached zero."


def make_recorder(fits_at, message="CUDA out of memory."):
    """Returns a training function that records its batch sizes and fails with `message` above `fits_at`."""
    seen = []

    def training_function(batch_size, *args, **kwargs):
        seen.append(batch_size)
        if batch_size > fits_at:
            raise RuntimeError(message)
        return batch_size

    return training_function, seen


def test_bare_decorator_starts_at_128_and_returns_result():
    seen = []

    @find_executable_batch_size
    def train(batch_size, factor):
        seen.append(batch_size)
        return batch_size * factor

    assert train(2) == 256
    assert seen == [128]


def test_called_directly_with_function_and_starting_batch_size():
    training_function, seen = make_recorder(fits_at=20)
    wrapped = find_executable_batch_size(training_function, starting_batch_size=30)
    assert wrapped() == 18
    assert seen == [30, 27, 24, 21, 18]


def test_keyword_and_positional_arguments_are_forwarded_after_batch_size():
    @find_executable_batch_size(starting_batch_size=4)
    def train(batch_size, model, optimizer=None, *, lr=0.0):
        return (batch_size, model, optimizer, lr)

    assert train("m", "o", lr=0.5) == (4, "m", "o", 0.5)
    assert train(model="m2", lr=1.5) == (4, "m2", None, 1.5)


def test_each_reduction_truncates_nine_tenths():
    training_function, seen = make_recorder(fits_at=1)
    wrapped = find_executable_batch_size(training_function, starting_batch_size=10)
    assert wrapped() == 1
    assert seen == [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]


@pytest.mark.parametrize(
    "message",
    [
        "CUDA out of memory.",
        "XPU out of memory. Tried to allocate 2.00 MiB",
        "prefix: HIP out of memory.",
        "MPS backend out of memory",
        "MPS backend out of memory (MPS allocated: 1 GB)",
        "cuDNN error: CUDNN_STATUS_NOT_SUPPORTED.",
        "cuDNN error: CUDNN_STATUS_NOT_SUPPORTED. This error may appear if you passed in a non-contiguous input.",
        "DefaultCPUAllocator: can't allocate memory",
        "[enforce fail at alloc_cpu.cpp:1] . DefaultCPUAllocator: can't allocate memory: you tried to allocate 8 bytes.",
        "FATAL ERROR :: MODULE:PT_DEVMEM Allocation failed",
        "FATAL ERROR :: MODULE:PT_DEVMEM Allocation failed for size::1024",
    ],
)
def test_out_of_memory_messages_reduce_the_batch_size(message):
    training_function, seen = make_recorder(fits_at=80, message=message)
    wrapped = find_executable_batch_size(training_function, starting_batch_size=100)
    assert wrapped() == 72
    assert seen == [100, 90, 81, 72]


def test_runtime_error_subclass_reduces_the_batch_size():
    class DeviceOutOfMemoryError(RuntimeError):
        pass

    seen = []

    @find_executable_batch_size(starting_batch_size=50)
    def train(batch_size):
        seen.append(batch_size)
        if batch_size > 40:
            raise DeviceOutOfMemoryError("CUDA out of memory.")
        return "done"

    assert train() == "done"
    assert seen == [50, 45, 40]


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("out of memory"),
        RuntimeError("CUDA out of memory"),
        RuntimeError("cuda out of Memory."),
        RuntimeError("something else went wrong"),
        RuntimeError(""),
        RuntimeError(),
        RuntimeError("CUDA out of memory.", "second argument"),
        MemoryError("CUDA out of memory."),
        ValueError("CUDA out of memory."),
        KeyError("MPS backend out of memory"),
    ],
)
def test_other_errors_propagate_after_a_single_attempt(error):
    seen = []

    @find_executable_batch_size(starting_batch_size=16)
    def train(batch_size):
        seen.append(batch_size)
        raise error

    with pytest.raises(error.__class__) as excinfo:
        train()
    assert excinfo.value.args == error.args
    assert seen == [16]


def test_other_error_after_reductions_propagates_and_keeps_reduced_size():
    seen = []

    @find_executable_batch_size(starting_batch_size=20)
    def train(batch_size):
        seen.append(batch_size)
        if batch_size > 16:
            raise RuntimeError("CUDA out of memory.")
        raise ValueError("Oops, we had an error!")

    with pytest.raises(ValueError, match=r"^Oops, we had an error!$"):
        train()
    assert seen == [20, 18, 16]

    with pytest.raises(ValueError, match=r"^Oops, we had an error!$"):
        train()
    assert seen == [20, 18, 16, 16]


def test_starting_batch_size_zero_raises_without_calling_function():
    seen = []

    @find_executable_batch_size(starting_batch_size=0)
    def train(batch_size):
        seen.append(batch_size)

    with pytest.raises(RuntimeError) as excinfo:
        train()
    assert excinfo.value.args == (ZERO_MESSAGE,)
    assert seen == []


def test_starting_batch_size_one_runs_when_it_fits():
    training_function, seen = make_recorder(fits_at=1)
    wrapped = find_executable_batch_size(training_function, starting_batch_size=1)
    assert wrapped() == 1
    assert seen == [1]


def test_starting_batch_size_one_reaches_zero_after_one_failure():
    training_function, seen = make_recorder(fits_at=0)
    wrapped = find_executable_batch_size(training_function, starting_batch_size=1)
    with pytest.raises(RuntimeError) as excinfo:
        wrapped()
    assert excinfo.value.args == (ZERO_MESSAGE,)
    assert seen == [1]


def test_approaching_zero_tries_every_size_then_reports_zero():
    training_function, seen = make_recorder(fits_at=0)
    wrapped = find_executable_batch_size(training_function, starting_batch_size=16)
    with pytest.raises(RuntimeError) as excinfo:
        wrapped()
    assert excinfo.value.args == (ZERO_MESSAGE,)
    assert seen == [16, 14, 12, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]


def test_second_call_resumes_from_the_batch_size_found_by_the_first():
    limit = {"fits_at": 100}
    seen = []

    @find_executable_batch_size(starting_batch_size=128)
    def train(batch_size):
        seen.append(batch_size)
        if batch_size > limit["fits_at"]:
            raise RuntimeError("CUDA out of memory.")
        return batch_size

    assert train() == 92
    assert seen == [128, 115, 103, 92]

    # The found batch size is kept: the next call starts there and never goes back up.
    assert train() == 92
    assert seen == [128, 115, 103, 92, 92]

    # A tighter limit reduces further from the kept size.
    limit["fits_at"] = 70
    assert train() == 65
    assert seen == [128, 115, 103, 92, 92, 92, 82, 73, 65]

    # More room does not bring the batch size back up.
    limit["fits_at"] = 1000
    assert train() == 65
    assert seen == [128, 115, 103, 92, 92, 92, 82, 73, 65, 65]


def test_after_reaching_zero_later_calls_fail_without_calling_function():
    training_function, seen = make_recorder(fits_at=0)
    wrapped = find_executable_batch_size(training_function, starting_batch_size=3)
    with pytest.raises(RuntimeError) as excinfo:
        wrapped()
    assert excinfo.value.args == (ZERO_MESSAGE,)
    assert seen == [3, 2, 1]

    with pytest.raises(RuntimeError) as excinfo:
        wrapped()
    assert excinfo.value.args == (ZERO_MESSAGE,)
    assert seen == [3, 2, 1]


def test_two_wrappers_keep_separate_batch_sizes():
    first_function, first_seen = make_recorder(fits_at=5)
    second_function, second_seen = make_recorder(fits_at=1000)
    decorate = find_executable_batch_size(starting_batch_size=8)
    first = decorate(first_function)
    second = decorate(second_function)

    assert first() == 5
    assert second() == 8
    assert first() == 5
    assert first_seen == [8, 7, 6, 5, 5]
    assert second_seen == [8]


def test_custom_reduce_batch_size_fn_decides_the_next_size():
    sizes = iter([40, 30, 7])
    reduce_calls = []

    def reduce_batch_size():
        reduce_calls.append("called")
        return next(sizes)

    training_function, seen = make_recorder(fits_at=10)
    wrapped = find_executable_batch_size(
        training_function, starting_batch_size=64, reduce_batch_size_fn=reduce_batch_size
    )
    assert wrapped() == 7
    assert seen == [64, 40, 30, 7]
    assert reduce_calls == ["called", "called", "called"]

    # No further reduction is asked for once a size fits, and the size is kept.
    assert wrapped() == 7
    assert seen == [64, 40, 30, 7, 7]
    assert len(reduce_calls) == 3


def test_custom_reduce_batch_size_fn_with_decorator_arguments():
    current = {"size": 64}

    def halve():
        current["size"] //= 2
        return current["size"]

    seen = []

    @find_executable_batch_size(starting_batch_size=64, reduce_batch_size_fn=halve)
    def train(batch_size, label):
        seen.append(batch_size)
        if batch_size > 8:
            raise RuntimeError("MPS backend out of memory")
        return (label, batch_size)

    assert train("run") == ("run", 8)
    assert seen == [64, 32, 16, 8]


def test_custom_reduce_batch_size_fn_returning_zero_reports_zero():
    training_function, seen = make_recorder(fits_at=0)
    wrapped = find_executable_batch_size(training_function, starting_batch_size=5, reduce_batch_size_fn=lambda: 0)
    with pytest.raises(RuntimeError) as excinfo:
        wrapped()
    assert excinfo.value.args == (ZERO_MESSAGE,)
    assert seen == [5]


def test_custom_reduce_batch_size_fn_is_not_called_for_other_errors():
    reduce_calls = []

    def reduce_batch_size():
        reduce_calls.append("called")
        return 1

    @find_executable_batch_size(starting_batch_size=5, reduce_batch_size_fn=reduce_batch_size)
    def train(batch_size):
        raise ValueError("not a memory problem")

    with pytest.raises(ValueError, match=r"^not a memory problem$"):
        train()
    assert reduce_calls == []


def test_passing_batch_size_explicitly_raises_type_error_naming_the_function():
    seen = []

    @find_executable_batch_size(starting_batch_size=128)
    def train(batch_size, arg1, arg2):
        seen.append(batch_size)

    with pytest.raises(TypeError) as excinfo:
        train(128, "hello", "world")
    assert excinfo.value.args == (
        "Batch size was passed into `train` as the first argument when called."
        "Remove this as the decorator already does so: `train(arg1=hello, arg2=world)`",
    )
    assert seen == []


def test_passing_batch_size_to_function_without_other_parameters():
    seen = []

    @find_executable_batch_size(starting_batch_size=128)
    def only_batch_size(batch_size):
        seen.append(batch_size)

    with pytest.raises(TypeError) as excinfo:
        only_batch_size(64)
    assert excinfo.value.args == (
        "Batch size was passed into `only_batch_size` as the first argument when called."
        "Remove this as the decorator already does so: `only_batch_size()`",
    )
    assert seen == []


def test_guard_does_not_fire_when_positional_arguments_fit():
    seen = []

    @find_executable_batch_size(starting_batch_size=32)
    def train(batch_size, arg1, arg2):
        seen.append((batch_size, arg1, arg2))
        return "ok"

    # Exactly as many positional arguments as the function has parameters besides batch_size.
    assert train("hello", "world") == "ok"
    assert train("hello", arg2="again") == "ok"
    assert seen == [(32, "hello", "world"), (32, "hello", "again")]

    # The guard keeps working after successful calls and leaves the batch size untouched.
    with pytest.raises(TypeError, match=r"^Batch size was passed into `train` as the first argument when called\."):
        train(32, "hello", "world")
    assert train("a", "b") == "ok"
    assert seen[-1] == (32, "a", "b")
    assert len(seen) == 3
