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

# Stands for three tests of tests/test_hooks.py (HooksModelTester) that named their execution device
# through accelerate.test_utils.torch_device. The execution device is named here as the processor.
import torch
import torch.nn as nn

from accelerate.hooks import (
    AlignDevicesHook,
    add_hook_to_module,
    attach_align_device_hook,
    remove_hook_from_module,
    remove_hook_from_submodules,
)


EXECUTION_DEVICE = "cpu"


class ModelForTest(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(3, 4)
        self.batchnorm = nn.BatchNorm1d(4)
        self.linear2 = nn.Linear(4, 5)

    def forward(self, x):
        return self.linear2(self.batchnorm(self.linear1(x)))


def test_align_devices_as_cpu_offload():
    model = ModelForTest()

    # Everything is on CPU
    assert model.linear1.weight.device == torch.device("cpu")
    assert model.batchnorm.weight.device == torch.device("cpu")
    assert model.linear2.weight.device == torch.device("cpu")

    # This will move each submodule on different devices
    hook_kwargs = {"execution_device": EXECUTION_DEVICE, "offload": True}

    add_hook_to_module(model.linear1, AlignDevicesHook(**hook_kwargs))
    add_hook_to_module(model.batchnorm, AlignDevicesHook(**hook_kwargs))
    add_hook_to_module(model.linear2, AlignDevicesHook(**hook_kwargs))

    # Parameters have been offloaded, so on the meta device
    assert model.linear1.weight.device == torch.device("meta")
    assert model.batchnorm.weight.device == torch.device("meta")
    assert model.linear2.weight.device == torch.device("meta")
    # Buffers are not included in the offload by default, so are on the execution device
    device = torch.device(hook_kwargs["execution_device"])
    assert model.batchnorm.running_mean.device == device

    x = torch.randn(2, 3)
    output = model(x)
    assert output.device == device

    # Removing hooks loads back the weights in the model.
    remove_hook_from_module(model.linear1)
    remove_hook_from_module(model.batchnorm)
    remove_hook_from_module(model.linear2)
    assert model.linear1.weight.device == torch.device("cpu")
    assert model.batchnorm.weight.device == torch.device("cpu")
    assert model.linear2.weight.device == torch.device("cpu")

    # Now test with buffers included in the offload
    hook_kwargs = {
        "execution_device": EXECUTION_DEVICE,
        "offload": True,
        "offload_buffers": True,
    }

    add_hook_to_module(model.linear1, AlignDevicesHook(**hook_kwargs))
    add_hook_to_module(model.batchnorm, AlignDevicesHook(**hook_kwargs))
    add_hook_to_module(model.linear2, AlignDevicesHook(**hook_kwargs))

    # Parameters have been offloaded, so on the meta device, buffers included
    assert model.linear1.weight.device == torch.device("meta")
    assert model.batchnorm.weight.device == torch.device("meta")
    assert model.linear2.weight.device == torch.device("meta")
    assert model.batchnorm.running_mean.device == torch.device("meta")

    x = torch.randn(2, 3)
    output = model(x)
    assert output.device == device

    # Removing hooks loads back the weights in the model.
    remove_hook_from_module(model.linear1)
    remove_hook_from_module(model.batchnorm)
    remove_hook_from_module(model.linear2)
    assert model.linear1.weight.device == torch.device("cpu")
    assert model.batchnorm.weight.device == torch.device("cpu")
    assert model.linear2.weight.device == torch.device("cpu")


def test_attach_align_device_hook_as_cpu_offload():
    model = ModelForTest()

    # Everything is on CPU
    assert model.linear1.weight.device == torch.device("cpu")
    assert model.batchnorm.weight.device == torch.device("cpu")
    assert model.linear2.weight.device == torch.device("cpu")

    # This will move each submodule on different devices
    execution_device = EXECUTION_DEVICE
    attach_align_device_hook(model, execution_device=execution_device, offload=True)

    # Parameters have been offloaded, so on the meta device
    assert model.linear1.weight.device == torch.device("meta")
    assert model.batchnorm.weight.device == torch.device("meta")
    assert model.linear2.weight.device == torch.device("meta")
    # Buffers are not included in the offload by default, so are on the execution device
    device = torch.device(execution_device)
    assert model.batchnorm.running_mean.device == device

    x = torch.randn(2, 3)
    output = model(x)
    assert output.device == device

    # Removing hooks loads back the weights in the model.
    remove_hook_from_submodules(model)
    assert model.linear1.weight.device == torch.device("cpu")
    assert model.batchnorm.weight.device == torch.device("cpu")
    assert model.linear2.weight.device == torch.device("cpu")

    # Now test with buffers included in the offload
    attach_align_device_hook(model, execution_device=execution_device, offload=True, offload_buffers=True)

    # Parameters have been offloaded, so on the meta device, buffers included
    assert model.linear1.weight.device == torch.device("meta")
    assert model.batchnorm.weight.device == torch.device("meta")
    assert model.linear2.weight.device == torch.device("meta")
    assert model.batchnorm.running_mean.device == torch.device("meta")

    x = torch.randn(2, 3)
    output = model(x)
    assert output.device == device

    # Removing hooks loads back the weights in the model.
    remove_hook_from_submodules(model)
    assert model.linear1.weight.device == torch.device("cpu")
    assert model.batchnorm.weight.device == torch.device("cpu")
    assert model.linear2.weight.device == torch.device("cpu")


def test_attach_align_device_hook_as_cpu_offload_with_weight_map():
    model = ModelForTest()

    # Everything is on CPU
    assert model.linear1.weight.device == torch.device("cpu")
    assert model.batchnorm.weight.device == torch.device("cpu")
    assert model.linear2.weight.device == torch.device("cpu")

    # This will move each submodule on different devices
    execution_device = EXECUTION_DEVICE
    attach_align_device_hook(model, execution_device=execution_device, offload=True, weights_map=model.state_dict())

    # Parameters have been offloaded, so on the meta device
    assert model.linear1.weight.device == torch.device("meta")
    assert model.batchnorm.weight.device == torch.device("meta")
    assert model.linear2.weight.device == torch.device("meta")
    # Buffers are not included in the offload by default, so are on the execution device
    device = torch.device(execution_device)
    assert model.batchnorm.running_mean.device == device

    x = torch.randn(2, 3)
    output = model(x)
    assert output.device == device

    # Removing hooks loads back the weights in the model.
    remove_hook_from_submodules(model)
    assert model.linear1.weight.device == torch.device("cpu")
    assert model.batchnorm.weight.device == torch.device("cpu")
    assert model.linear2.weight.device == torch.device("cpu")

    # Now test with buffers included in the offload
    attach_align_device_hook(
        model,
        execution_device=execution_device,
        offload=True,
        weights_map=model.state_dict(),
        offload_buffers=True,
    )

    # Parameters have been offloaded, so on the meta device, buffers included
    assert model.linear1.weight.device == torch.device("meta")
    assert model.batchnorm.weight.device == torch.device("meta")
    assert model.linear2.weight.device == torch.device("meta")
    assert model.batchnorm.running_mean.device == torch.device("meta")

    x = torch.randn(2, 3)
    output = model(x)
    assert output.device == device

    # Removing hooks loads back the weights in the model.
    remove_hook_from_submodules(model)
    assert model.linear1.weight.device == torch.device("cpu")
    assert model.batchnorm.weight.device == torch.device("cpu")
    assert model.linear2.weight.device == torch.device("cpu")
