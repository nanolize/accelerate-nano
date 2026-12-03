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
"""init_empty_weights and init_on_device: where parameters and buffers of a module created inside them live."""

import pytest
import torch
import torch.nn as nn

import accelerate
from accelerate.big_modeling import init_empty_weights, init_on_device


META = torch.device("meta")
CPU = torch.device("cpu")


class ModuleWithFrozenParameter(nn.Module):
    def __init__(self):
        super().__init__()
        self.frozen = nn.Parameter(torch.ones(2, 3), requires_grad=False)
        self.trained = nn.Parameter(torch.ones(3))
        self.register_parameter("absent", None)
        self.register_buffer("counter", torch.arange(4))


def test_init_empty_weights_puts_parameters_on_meta_and_keeps_their_shape():
    with init_empty_weights():
        module = nn.Linear(4, 5)
    assert module.weight.device == META
    assert module.bias.device == META
    assert tuple(module.weight.shape) == (5, 4)
    assert tuple(module.bias.shape) == (5,)
    assert isinstance(module.weight, nn.Parameter)
    assert module.weight.dtype == torch.float32


def test_init_empty_weights_keeps_requires_grad_and_none_parameters():
    with init_empty_weights():
        module = ModuleWithFrozenParameter()
    assert module.frozen.device == META
    assert module.frozen.requires_grad is False
    assert module.trained.device == META
    assert module.trained.requires_grad is True
    assert module.absent is None
    assert sorted(name for name, _ in module.named_parameters()) == ["frozen", "trained"]


def test_init_empty_weights_leaves_buffers_with_their_values_by_default():
    with init_empty_weights():
        module = ModuleWithFrozenParameter()
        norm = nn.BatchNorm1d(4)
    assert module.counter.device == CPU
    assert module.counter.tolist() == [0, 1, 2, 3]
    assert norm.weight.device == META
    assert norm.running_mean.device == CPU
    assert norm.running_var.tolist() == [1.0, 1.0, 1.0, 1.0]


def test_init_empty_weights_include_buffers_false_is_the_default_behavior():
    with init_empty_weights(include_buffers=False):
        norm = nn.BatchNorm1d(3)
    assert norm.bias.device == META
    assert norm.running_var.device == CPU


def test_init_empty_weights_include_buffers_true_puts_buffers_on_meta():
    with init_empty_weights(include_buffers=True):
        module = ModuleWithFrozenParameter()
        norm = nn.BatchNorm1d(4)
    assert module.frozen.device == META
    assert module.counter.device == META
    assert tuple(module.counter.shape) == (4,)
    assert norm.weight.device == META
    assert norm.running_mean.device == META
    assert norm.num_batches_tracked.device == META


def test_include_buffers_true_also_moves_tensors_created_inside_the_block():
    with init_empty_weights(include_buffers=True):
        inside = torch.ones(2)
    with init_empty_weights():
        inside_default = torch.ones(2)
    assert inside.device == META
    assert inside_default.device == CPU
    assert inside_default.tolist() == [1.0, 1.0]


def test_environment_flag_switches_buffers_on_when_argument_is_not_given(monkeypatch):
    monkeypatch.setenv("ACCELERATE_INIT_INCLUDE_BUFFERS", "1")
    with init_empty_weights():
        from_flag = nn.BatchNorm1d(2)
    with init_empty_weights(include_buffers=False):
        from_argument = nn.BatchNorm1d(2)
    monkeypatch.setenv("ACCELERATE_INIT_INCLUDE_BUFFERS", "0")
    with init_empty_weights():
        flag_off = nn.BatchNorm1d(2)
    assert from_flag.running_mean.device == META
    assert from_argument.running_mean.device == CPU
    assert from_argument.weight.device == META
    assert flag_off.running_mean.device == CPU
    assert flag_off.weight.device == META


@pytest.mark.parametrize("include_buffers", [False, True])
def test_modules_created_after_the_block_are_real_again(include_buffers):
    with init_empty_weights(include_buffers=include_buffers):
        empty = nn.BatchNorm1d(4)
    after = nn.BatchNorm1d(4)
    assert empty.weight.device == META
    assert after.weight.device == CPU
    assert after.running_mean.device == CPU
    assert after.weight.tolist() == [1.0, 1.0, 1.0, 1.0]
    assert torch.ones(1).device == CPU


@pytest.mark.parametrize("include_buffers", [False, True])
def test_an_error_inside_the_block_propagates_and_the_block_is_left(include_buffers):
    with pytest.raises(KeyError, match="boom"):
        with init_empty_weights(include_buffers=include_buffers):
            inside = nn.Linear(2, 2)
            raise KeyError("boom")
    after = nn.Linear(2, 2)
    assert inside.weight.device == META
    assert after.weight.device == CPU
    assert after.bias.device == CPU


def test_nested_blocks_and_a_block_used_twice_in_a_row():
    with init_empty_weights():
        outer_before = nn.Linear(2, 3)
        with init_empty_weights():
            inner = nn.Linear(2, 3)
        outer_after = nn.Linear(2, 3)
    with init_empty_weights():
        second = nn.Linear(2, 3)
    last = nn.Linear(2, 3)
    assert [m.weight.device for m in (outer_before, inner, outer_after, second)] == [META] * 4
    assert last.weight.device == CPU


def test_the_block_reaches_submodules_of_a_container():
    with init_empty_weights():
        model = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4), nn.Linear(4, 5))
    devices = {name: str(param.device) for name, param in model.named_parameters()}
    assert devices == {
        "0.weight": "meta",
        "0.bias": "meta",
        "1.weight": "meta",
        "1.bias": "meta",
        "2.weight": "meta",
        "2.bias": "meta",
    }
    assert {name: str(buf.device) for name, buf in model.named_buffers()} == {
        "1.running_mean": "cpu",
        "1.running_var": "cpu",
        "1.num_batches_tracked": "cpu",
    }
    assert sum(param.numel() for param in model.parameters()) == 49


def test_top_level_init_empty_weights_behaves_the_same():
    with accelerate.init_empty_weights():
        module = nn.Linear(2, 3)
    with accelerate.init_empty_weights(include_buffers=True):
        norm = nn.BatchNorm1d(2)
    assert module.weight.device == META
    assert tuple(module.weight.shape) == (3, 2)
    assert norm.running_mean.device == META


def test_init_on_device_meta_matches_init_empty_weights():
    with init_on_device(META):
        norm = nn.BatchNorm1d(3)
    with init_on_device(META, include_buffers=True):
        norm_with_buffers = nn.BatchNorm1d(3)
    assert norm.weight.device == META
    assert norm.running_mean.device == CPU
    assert norm_with_buffers.weight.device == META
    assert norm_with_buffers.running_mean.device == META


@pytest.mark.parametrize("include_buffers", [None, False, True])
def test_init_on_device_cpu_keeps_values_and_parameter_attributes(include_buffers):
    with init_on_device(CPU, include_buffers=include_buffers):
        module = ModuleWithFrozenParameter()
    assert module.frozen.device == CPU
    assert module.frozen.requires_grad is False
    assert module.trained.requires_grad is True
    assert isinstance(module.trained, nn.Parameter)
    assert module.frozen.tolist() == [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
    assert module.counter.device == CPU
    assert module.counter.tolist() == [0, 1, 2, 3]


def test_init_on_device_cpu_model_computes_like_one_built_outside():
    torch.manual_seed(0)
    reference = nn.Linear(3, 2)
    torch.manual_seed(0)
    with init_on_device(CPU):
        module = nn.Linear(3, 2)
    x = torch.tensor([[1.0, 2.0, 3.0]])
    assert torch.equal(module.weight, reference.weight)
    assert torch.equal(module(x), reference(x))
