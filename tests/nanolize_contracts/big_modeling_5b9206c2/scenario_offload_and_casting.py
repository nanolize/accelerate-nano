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
"""Inputs for cpu_offload, disk_offload, cpu_offload_with_hook and attach_layerwise_casting_hooks on the processor."""

import os

import torch
import torch.nn as nn

from accelerate.big_modeling import attach_layerwise_casting_hooks, cpu_offload, cpu_offload_with_hook, disk_offload


class ModelForTest(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(3, 4)
        self.batchnorm = nn.BatchNorm1d(4)
        self.linear2 = nn.Linear(4, 5)

    def forward(self, x):
        return self.linear2(self.batchnorm(self.linear1(x)))


def make_model(seed=0):
    torch.manual_seed(seed)
    return ModelForTest().eval()


def devices_of(model):
    tensors = list(model.named_parameters()) + list(model.named_buffers())
    return {name: str(tensor.device) for name, tensor in tensors}


def dtypes_of(model):
    return {name: str(param.dtype) for name, param in model.named_parameters()}


def rounded(tensor):
    return [[round(value, 3) for value in row] for row in tensor.tolist()]


X = [[0.5, -1.0, 2.0], [1.5, 0.25, -0.75]]


def scenario_cpu_offload_default_arguments():
    model = make_model()
    expected = model(torch.tensor(X))
    cpu_offload(model)
    output = model(torch.tensor(X))
    return [devices_of(model), rounded(output), bool(torch.allclose(output, expected, atol=1e-6))]


def scenario_cpu_offload_with_offloaded_buffers():
    model = make_model()
    cpu_offload(model, execution_device=torch.device("cpu"), offload_buffers=True)
    before = devices_of(model)
    output = model(torch.tensor(X))
    return [before, devices_of(model), rounded(output)]


def scenario_cpu_offload_state_dict_of_another_model():
    model = make_model(seed=1)
    other = make_model(seed=2)
    state_dict = {name: tensor.clone() for name, tensor in other.state_dict().items()}
    cpu_offload(model, execution_device=torch.device("cpu"), state_dict=state_dict)
    output = model(torch.tensor(X))
    return [rounded(output), bool(torch.allclose(output, other(torch.tensor(X)), atol=1e-6))]


def scenario_disk_offload_into_new_nested_folder(tmp_path):
    model = make_model()
    folder = os.path.join(str(tmp_path), "new", "deep")
    disk_offload(model, folder)
    output = model(torch.tensor(X))
    return [sorted(os.listdir(folder)), devices_of(model), rounded(output)]


def scenario_disk_offload_folder_already_offloaded(tmp_path):
    first = make_model(seed=1)
    expected = first(torch.tensor(X))
    disk_offload(first, str(tmp_path))
    second = make_model(seed=2)
    disk_offload(second, str(tmp_path))
    output = second(torch.tensor(X))
    return [rounded(output), bool(torch.allclose(output, expected, atol=1e-6))]


def scenario_disk_offload_with_offloaded_buffers(tmp_path):
    model = make_model()
    disk_offload(model, tmp_path, execution_device=torch.device("cpu"), offload_buffers=True)
    output = model(torch.tensor(X))
    return [devices_of(model), rounded(output)]


def scenario_hook_on_cpu_forward_then_offload_then_remove():
    torch.manual_seed(0)
    model = nn.Linear(3, 2)
    returned, hook = cpu_offload_with_hook(model, execution_device="cpu")
    first = returned(torch.tensor(X))
    hook.offload()
    second = returned(torch.tensor(X))
    hook.remove()
    third = returned(torch.tensor(X))
    return [rounded(first), rounded(second), rounded(third), str(returned.weight.device)]


def scenario_layerwise_casting_half_storage_float_compute():
    model = make_model()
    result = attach_layerwise_casting_hooks(model, torch.float16, torch.float32)
    before = dtypes_of(model)
    output = model(torch.tensor(X))
    return [result, before, str(output.dtype), dtypes_of(model), rounded(output)]


def scenario_layerwise_casting_skip_pattern_tuple():
    model = make_model()
    attach_layerwise_casting_hooks(model, torch.float16, torch.float32, skip_modules_pattern=("linear2",))
    return dtypes_of(model)


def scenario_layerwise_casting_skip_linear_class():
    model = make_model()
    attach_layerwise_casting_hooks(model, torch.float16, torch.float32, skip_modules_classes=(nn.Linear,))
    return dtypes_of(model)


def scenario_layerwise_casting_on_a_single_linear_layer():
    torch.manual_seed(0)
    layer = nn.Linear(2, 2)
    attach_layerwise_casting_hooks(layer, torch.float64, torch.float32)
    before = str(layer.weight.dtype)
    output = layer(torch.ones(1, 2))
    return [before, str(output.dtype), str(layer.weight.dtype), rounded(output)]
