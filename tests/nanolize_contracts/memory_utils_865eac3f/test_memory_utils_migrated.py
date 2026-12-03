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


EXPECTED_BATCH_SIZES = [
    128,
    115,
    103,
    92,
    82,
    73,
    65,
    58,
    52,
    46,
    41,
    36,
    32,
    28,
    25,
    22,
    19,
    17,
    15,
    13,
    11,
    9,
    8,
]


def raise_fake_out_of_memory():
    # The original builds this message from the device the tests run on; without an accelerator that is the CPU.
    raise RuntimeError("CPU out of memory.")


def test_memory_implicit():
    batch_sizes = []

    @find_executable_batch_size(starting_batch_size=128)
    def mock_training_loop_function(batch_size):
        nonlocal batch_sizes
        batch_sizes.append(batch_size)
        if batch_size != 8:
            raise_fake_out_of_memory()

    mock_training_loop_function()
    assert batch_sizes == EXPECTED_BATCH_SIZES


def test_memory_explicit():
    batch_sizes = []

    @find_executable_batch_size(starting_batch_size=128)
    def mock_training_loop_function(batch_size, arg1):
        nonlocal batch_sizes
        batch_sizes.append(batch_size)
        if batch_size != 8:
            raise_fake_out_of_memory()
        return batch_size, arg1

    bs, arg1 = mock_training_loop_function("hello")
    assert batch_sizes == EXPECTED_BATCH_SIZES
    assert [bs, arg1] == [8, "hello"]


def test_approach_zero():
    @find_executable_batch_size(starting_batch_size=16)
    def mock_training_loop_function(batch_size):
        if batch_size > 0:
            raise_fake_out_of_memory()
        pass

    # The original's message check follows the raising call inside its `assertRaises` block and never runs:
    # what it asserts is the class of the error.
    with pytest.raises(RuntimeError):
        mock_training_loop_function()


def test_verbose_guard():
    @find_executable_batch_size(starting_batch_size=128)
    def mock_training_loop_function(batch_size, arg1, arg2):
        if batch_size != 8:
            raise raise_fake_out_of_memory()

    # As above, the original's message checks are never reached: it asserts that a TypeError is raised.
    with pytest.raises(TypeError):
        mock_training_loop_function(128, "hello", "world")
