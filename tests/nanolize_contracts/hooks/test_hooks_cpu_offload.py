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

# CpuOffload and UserCpuOffloadHook, on the processor and the meta device only.
import pytest
import torch
import torch.nn as nn

from accelerate.hooks import (
    CpuOffload,
    ModelHook,
    UserCpuOffloadHook,
    add_hook_to_module,
    remove_hook_from_module,
)


CPU = torch.device("cpu")
META = torch.device("meta")


class CountingHook(ModelHook):
    def __init__(self):
        self.inits = []
        self.detached = 0

    def init_hook(self, module):
        self.inits.append(module)
        return module

    def post_forward(self, module, output):
        return output + 1

    def detach_hook(self, module):
        self.detached += 1
        return module


def make_linear():
    linear = nn.Linear(2, 2)
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        linear.bias.copy_(torch.tensor([0.5, -0.5]))
    return linear


def test_cpu_offload_keeps_its_arguments():
    hook = CpuOffload(execution_device="cpu")
    assert isinstance(hook, ModelHook)
    assert hook.execution_device == "cpu"
    assert hook.prev_module_hook is None

    previous = UserCpuOffloadHook(make_linear(), hook)
    second = CpuOffload(execution_device=CPU, prev_module_hook=previous)
    assert second.execution_device == CPU
    assert second.prev_module_hook == previous


def test_cpu_offload_default_execution_device_is_a_device():
    hook = CpuOffload()
    assert isinstance(hook.execution_device, torch.device)


def test_cpu_offload_init_hook_returns_the_module_on_the_processor():
    linear = make_linear()
    hook = CpuOffload(execution_device=CPU)
    returned = hook.init_hook(linear)
    assert returned == linear
    assert linear.weight.device == CPU
    assert linear.weight.tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_cpu_offload_pre_forward_on_the_execution_device_returns_arguments_unchanged():
    linear = make_linear()
    hook = CpuOffload(execution_device=CPU)
    x = torch.tensor([1.0, 1.0])
    args, kwargs = hook.pre_forward(linear, x, 3, key="value")
    assert len(args) == 2
    assert args[0].tolist() == [1.0, 1.0]
    assert args[1] == 3
    assert kwargs == {"key": "value"}
    assert linear.weight.device == CPU


def test_cpu_offload_pre_forward_moves_module_and_arguments_to_execution_device():
    linear = make_linear()
    hook = CpuOffload(execution_device=META)
    args, kwargs = hook.pre_forward(linear, torch.ones(1, 2), mask=torch.ones(3), name="n")
    assert linear.weight.device == META
    assert linear.bias.device == META
    assert args[0].device == META
    assert args[0].shape == (1, 2)
    assert kwargs["mask"].device == META
    assert kwargs["name"] == "n"


def test_cpu_offload_hook_moves_the_model_at_its_first_forward_and_leaves_it_there():
    linear = make_linear()
    add_hook_to_module(linear, CpuOffload(execution_device=META))
    # Attaching the hook leaves the model on the processor.
    assert linear.weight.device == CPU

    output = linear(torch.ones(1, 2))
    assert output.device == META
    assert output.shape == (1, 2)
    assert linear.weight.device == META

    # The model is not offloaded after the forward, nor when the hook is removed.
    output = linear(torch.ones(3, 2, device="meta"))
    assert output.device == META
    assert output.shape == (3, 2)
    assert linear.weight.device == META
    remove_hook_from_module(linear)
    assert linear.weight.device == META
    assert linear.bias.device == META


def test_cpu_offload_hook_on_the_processor_computes_the_plain_forward():
    linear = make_linear()
    add_hook_to_module(linear, CpuOffload(execution_device=CPU))
    output = linear(torch.tensor([[1.0, 1.0]]))
    assert output.device == CPU
    assert output.flatten().tolist() == pytest.approx([3.5, 6.5])
    assert linear.weight.device == CPU


def test_previous_module_is_offloaded_before_forward_when_it_is_not_on_the_processor():
    previous_model = make_linear().to("meta")
    previous_hook = CountingHook()
    previous = UserCpuOffloadHook(previous_model, previous_hook)

    linear = make_linear()
    add_hook_to_module(linear, CpuOffload(execution_device=CPU, prev_module_hook=previous))
    assert previous_hook.inits == []

    output = linear(torch.tensor([[1.0, 1.0]]))
    assert output.flatten().tolist() == pytest.approx([3.5, 6.5])
    assert previous_hook.inits == [previous_model]

    # The counting hook does not move its model, so the next forward offloads it again.
    linear(torch.tensor([[1.0, 1.0]]))
    assert previous_hook.inits == [previous_model, previous_model]


def test_previous_module_on_the_processor_is_not_offloaded_again():
    previous_model = make_linear()
    previous_hook = CountingHook()
    previous = UserCpuOffloadHook(previous_model, previous_hook)

    linear = make_linear()
    add_hook_to_module(linear, CpuOffload(execution_device=CPU, prev_module_hook=previous))
    output = linear(torch.tensor([[1.0, 1.0]]))
    assert output.flatten().tolist() == pytest.approx([3.5, 6.5])
    assert previous_hook.inits == []


def test_previous_hook_that_is_no_user_cpu_offload_hook_is_ignored():
    linear = make_linear()
    hook = CpuOffload(execution_device=CPU, prev_module_hook="not a hook")
    assert hook.prev_module_hook == "not a hook"
    add_hook_to_module(linear, hook)
    output = linear(torch.tensor([[1.0, 1.0]]))
    assert output.flatten().tolist() == pytest.approx([3.5, 6.5])


def test_user_cpu_offload_hook_keeps_model_and_hook():
    linear = make_linear()
    hook = CountingHook()
    user_hook = UserCpuOffloadHook(linear, hook)
    assert user_hook.model == linear
    assert user_hook.hook == hook
    assert hook.inits == []


def test_user_cpu_offload_hook_offload_calls_init_hook_of_its_hook_each_time():
    linear = make_linear()
    hook = CountingHook()
    user_hook = UserCpuOffloadHook(linear, hook)
    assert user_hook.offload() is None
    assert hook.inits == [linear]
    user_hook.offload()
    assert hook.inits == [linear, linear]
    assert hook.detached == 0


def test_user_cpu_offload_hook_offload_leaves_a_model_on_the_processor_usable():
    linear = make_linear()
    hook = CpuOffload(execution_device=CPU)
    add_hook_to_module(linear, hook)
    user_hook = UserCpuOffloadHook(linear, hook)
    linear(torch.tensor([[1.0, 1.0]]))
    user_hook.offload()
    assert linear.weight.device == CPU
    assert linear(torch.tensor([[1.0, 1.0]])).flatten().tolist() == pytest.approx([3.5, 6.5])


def test_user_cpu_offload_hook_remove_detaches_the_hook_from_the_model():
    linear = make_linear()
    hook = CountingHook()
    add_hook_to_module(linear, hook)
    user_hook = UserCpuOffloadHook(linear, hook)
    x = torch.tensor([[1.0, 1.0]])
    assert linear(x).flatten().tolist() == pytest.approx([4.5, 7.5])

    assert user_hook.remove() is None
    assert hook.detached == 1
    assert linear(x).flatten().tolist() == pytest.approx([3.5, 6.5])

    # Removing again finds no hook on the model.
    user_hook.remove()
    assert hook.detached == 1
    assert linear(x).flatten().tolist() == pytest.approx([3.5, 6.5])
