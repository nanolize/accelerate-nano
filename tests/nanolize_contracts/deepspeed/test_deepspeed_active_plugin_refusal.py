# Copyright 2026 The HuggingFace Team. All rights reserved.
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
"""`get_active_deepspeed_plugin` refuses a state that does not run under DeepSpeed."""

import pytest

from accelerate import Accelerator, PartialState
from accelerate.state import AcceleratorState
from accelerate.utils import DistributedType
from accelerate.utils.deepspeed import get_active_deepspeed_plugin


MESSAGE = (
    "Couldn't retrieve the active `DeepSpeedPlugin` as none were enabled. "
    "Please make sure that either `Accelerator` is configured for `deepspeed` "
    "or make sure that the desired `DeepSpeedPlugin` has been enabled "
    "(`AcceleratorState().select_deepspeed_plugin(name)`) "
    "before calling this function."
)


def test_state_of_cpu_accelerator_has_no_active_plugin():
    accelerator = Accelerator(cpu=True)
    assert accelerator.state.distributed_type == DistributedType.NO

    with pytest.raises(ValueError) as raised:
        get_active_deepspeed_plugin(accelerator.state)

    assert str(raised.value) == MESSAGE


def test_accelerator_state_singleton_has_no_active_plugin():
    Accelerator(cpu=True)

    with pytest.raises(ValueError) as raised:
        get_active_deepspeed_plugin(AcceleratorState())

    assert str(raised.value) == MESSAGE


def test_partial_state_has_no_active_plugin():
    state = PartialState(cpu=True)
    assert state.distributed_type == DistributedType.NO

    with pytest.raises(ValueError) as raised:
        get_active_deepspeed_plugin(state)

    assert str(raised.value) == MESSAGE


def test_refusal_repeats_and_agrees_with_the_accelerator_property():
    accelerator = Accelerator(cpu=True)

    for _ in range(2):
        with pytest.raises(ValueError) as raised:
            get_active_deepspeed_plugin(accelerator.state)
        assert str(raised.value) == MESSAGE

    # Without DeepSpeed the accelerator reports no plugin where the function refuses.
    assert accelerator.deepspeed_plugin is None
    assert accelerator.state.deepspeed_plugin is None
