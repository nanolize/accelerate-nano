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
"""
LocalSGD in a single process (`DistributedType.NO`): there is nothing to average over, so the context manager and
`step()` leave the model alone, whatever `enabled` and `local_sgd_steps` are.
"""

import pytest
import torch

from accelerate import Accelerator, DistributedType
from accelerate.local_sgd import LocalSGD


def make_model():
    model = torch.nn.Linear(2, 1)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.5, -2.0]]))
        model.bias.fill_(0.25)
    return model


def values(model):
    return [param.detach().reshape(-1).tolist() for param in model.parameters()]


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("local_sgd_steps", [1, 2, 8])
def test_single_process_steps_leave_parameters_unchanged(enabled, local_sgd_steps):
    accelerator = Accelerator(cpu=True)
    assert accelerator.distributed_type == DistributedType.NO
    # a plain module, as `Accelerator.prepare` returns it in a single process
    model = accelerator.prepare(make_model())

    step_results = []
    after_step = []
    with LocalSGD(accelerator=accelerator, model=model, local_sgd_steps=local_sgd_steps, enabled=enabled) as local_sgd:
        assert isinstance(local_sgd, LocalSGD)
        for _ in range(5):
            step_results.append(local_sgd.step())
            after_step.append(values(model))

    assert step_results == [None] * 5
    assert after_step == [[[1.5, -2.0], [0.25]]] * 5
    assert values(model) == [[1.5, -2.0], [0.25]]


def test_single_process_keeps_optimizer_updates_between_steps():
    accelerator = Accelerator(cpu=True)
    assert accelerator.distributed_type == DistributedType.NO
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    model, optimizer = accelerator.prepare(model, optimizer)
    inputs = torch.tensor([[1.0, 2.0]])

    seen = []
    with LocalSGD(accelerator=accelerator, model=model, local_sgd_steps=2) as local_sgd:
        for _ in range(3):
            optimizer.zero_grad()
            # the output is 1.5 - 4.0 + 0.25 at first; its gradient is 1, 2 for the weight and 1 for the bias
            model(inputs).sum().backward()
            optimizer.step()
            local_sgd.step()
            seen.append(values(model))

    assert seen[0] == [pytest.approx([1.0, -3.0]), pytest.approx([-0.25])]
    assert seen[1] == [pytest.approx([0.5, -4.0]), pytest.approx([-0.75])]
    assert seen[2] == [pytest.approx([0.0, -5.0]), pytest.approx([-1.25])]
    assert values(model) == [pytest.approx([0.0, -5.0]), pytest.approx([-1.25])]


def test_single_process_error_in_the_block_is_not_swallowed():
    accelerator = Accelerator(cpu=True)
    model = make_model()

    with pytest.raises(ValueError, match="stop training"):
        with LocalSGD(accelerator=accelerator, model=model, local_sgd_steps=1) as local_sgd:
            local_sgd.step()
            raise ValueError("stop training")

    assert values(model) == [[1.5, -2.0], [0.25]]


def test_single_process_context_can_be_entered_again_after_leaving_it():
    accelerator = Accelerator(cpu=True)
    model = make_model()
    local_sgd = LocalSGD(accelerator=accelerator, model=model, local_sgd_steps=1)

    for _ in range(2):
        with local_sgd as entered:
            assert isinstance(entered, LocalSGD)
            assert entered.step() is None
            assert local_sgd.step() is None
        assert values(model) == [[1.5, -2.0], [0.25]]
