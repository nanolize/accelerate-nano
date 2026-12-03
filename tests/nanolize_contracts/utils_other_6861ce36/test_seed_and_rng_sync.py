# Copyright 2025 The HuggingFace Team. All rights reserved.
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
import random

import numpy as np
import pytest
import torch

from accelerate import Accelerator
from accelerate.utils import set_seed, synchronize_rng_states
from accelerate.utils.random import set_seed as random_module_set_seed


def draw():
    return random.random(), float(np.random.rand()), torch.rand(2).tolist()


def test_set_seed_seeds_python_numpy_and_torch():
    assert set_seed(42) is None
    python_value, numpy_value, torch_values = draw()
    assert python_value == pytest.approx(0.6394267984578837, abs=1e-12)
    assert numpy_value == pytest.approx(0.3745401188473625, abs=1e-12)
    assert torch_values == pytest.approx([0.8822692632675171, 0.9150039553642273], abs=1e-6)

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    assert draw() == (python_value, numpy_value, torch_values)


def test_set_seed_repeated_gives_the_same_sequence_and_another_seed_a_different_one():
    set_seed(7)
    first = draw()
    second = draw()
    set_seed(7)
    assert draw() == first
    assert draw() == second
    assert first != second
    set_seed(8)
    assert draw() != first


def test_set_seed_of_the_random_module_is_the_same_helper():
    set_seed(123)
    expected = draw()
    random_module_set_seed(123)
    assert draw() == expected


def test_set_seed_smallest_seed_and_rejected_seeds():
    set_seed(0)
    first = draw()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    assert draw() == first
    with pytest.raises(ValueError):
        set_seed(-1)
    with pytest.raises(ValueError):
        set_seed(2**32)


def test_set_seed_device_specific_adds_the_process_index():
    accelerator = Accelerator(cpu=True)
    assert accelerator.process_index == 0
    set_seed(5, device_specific=True)
    shifted = draw()
    set_seed(5 + accelerator.process_index)
    assert draw() == shifted


def test_set_seed_deterministic_switches_deterministic_algorithms_on():
    before = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        set_seed(3)
        assert torch.are_deterministic_algorithms_enabled() is False
        set_seed(3, deterministic=True)
        assert torch.are_deterministic_algorithms_enabled() is True
        # a later call without the flag does not switch them off again
        set_seed(3)
        assert torch.are_deterministic_algorithms_enabled() is True
    finally:
        torch.use_deterministic_algorithms(before)


def test_synchronize_rng_states_keeps_the_torch_state_in_one_process():
    Accelerator(cpu=True)
    torch.manual_seed(11)
    expected = torch.rand(3)
    torch.manual_seed(11)
    state = torch.get_rng_state().clone()
    assert synchronize_rng_states(["torch"]) is None
    assert torch.equal(torch.get_rng_state(), state)
    assert torch.equal(torch.rand(3), expected)


def test_synchronize_rng_states_keeps_a_generator_state_and_takes_several_types():
    Accelerator(cpu=True)
    generator = torch.Generator().manual_seed(3)
    expected = torch.rand(3, generator=torch.Generator().manual_seed(3))
    state = generator.get_state().clone()
    torch.manual_seed(11)
    torch_state = torch.get_rng_state().clone()
    synchronize_rng_states(["generator"], generator=generator)
    synchronize_rng_states(["torch", "generator"], generator=generator)
    assert torch.equal(generator.get_state(), state)
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert torch.equal(torch.rand(3, generator=generator), expected)


def test_synchronize_rng_states_with_no_type_does_nothing():
    torch.manual_seed(11)
    state = torch.get_rng_state().clone()
    assert synchronize_rng_states([]) is None
    assert torch.equal(torch.get_rng_state(), state)


def test_synchronize_rng_states_needs_a_generator_for_the_generator_type():
    Accelerator(cpu=True)
    with pytest.raises(AssertionError, match="Need a generator to synchronize its seed."):
        synchronize_rng_states(["generator"])
    with pytest.raises(AssertionError, match="Need a generator to synchronize its seed."):
        synchronize_rng_states(["torch", "generator"])


def test_synchronize_rng_states_rejects_a_type_that_is_no_device():
    Accelerator(cpu=True)
    with pytest.raises(AssertionError, match="Can't synchronize FOO seeds without that device."):
        synchronize_rng_states(["foo"])
