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

# Inputs for the hooks leaf whose results are recorded on the original.
import torch
import torch.nn as nn

from accelerate.hooks import (
    AlignDevicesHook,
    CpuOffload,
    ModelHook,
    SequentialHook,
    UserCpuOffloadHook,
    add_hook_to_module,
    attach_align_device_hook,
    remove_hook_from_module,
    remove_hook_from_submodules,
)


class Doubler(nn.Module):
    def forward(self, x, offset=0):
        return x * 2 + offset


class Recorder(ModelHook):
    def __init__(self, name, events):
        self.name = name
        self.events = events

    def init_hook(self, module):
        self.events.append(self.name + ".init")
        return module

    def pre_forward(self, module, *args, **kwargs):
        self.events.append(self.name + ".pre")
        return args, kwargs

    def post_forward(self, module, output):
        self.events.append(self.name + ".post")
        return output

    def detach_hook(self, module):
        self.events.append(self.name + ".detach")
        return module


class Small(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2)
        self.norm = nn.BatchNorm1d(2)
        with torch.no_grad():
            self.linear.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
            self.linear.bias.copy_(torch.tensor([0.5, -0.5]))

    def forward(self, x):
        return self.norm(self.linear(x))


def devices(model):
    return {name: str(tensor.device) for name, tensor in sorted(model.state_dict(keep_vars=True).items())}


def scenario_model_hook_pre_forward_without_arguments():
    return repr(ModelHook().pre_forward(Doubler()))


def scenario_model_hook_pre_forward_with_args_and_kwargs():
    return repr(ModelHook().pre_forward(Doubler(), 1, [2], a="b"))


def scenario_sequential_hook_empty_events():
    hook = SequentialHook()
    return [repr(hook.pre_forward(Doubler(), 1, k=2)), hook.post_forward(Doubler(), "out"), len(hook.hooks)]


def scenario_add_hook_then_forward_then_remove_events():
    events = []
    module = Doubler()
    add_hook_to_module(module, Recorder("a", events))
    result = module(torch.tensor([1.0])).tolist()
    remove_hook_from_module(module)
    return [events, result, module(torch.tensor([1.0])).tolist()]


def scenario_replace_hook_events():
    events = []
    module = Doubler()
    add_hook_to_module(module, Recorder("a", events))
    add_hook_to_module(module, Recorder("b", events))
    module(torch.tensor([1.0]))
    remove_hook_from_module(module)
    return events


def scenario_append_hook_events():
    events = []
    module = Doubler()
    add_hook_to_module(module, Recorder("a", events))
    add_hook_to_module(module, Recorder("b", events), append=True)
    module(torch.tensor([1.0]))
    remove_hook_from_module(module)
    return events


def scenario_append_three_hooks_events():
    events = []
    module = Doubler()
    for name in ("a", "b", "c"):
        add_hook_to_module(module, Recorder(name, events), append=True)
    del events[:]
    module(torch.tensor([1.0]))
    return events


def scenario_remove_hook_twice_events():
    events = []
    module = Doubler()
    add_hook_to_module(module, Recorder("a", events))
    remove_hook_from_module(module)
    remove_hook_from_module(module)
    return events


def scenario_remove_hook_recurse_events():
    events = []
    outer = nn.Sequential(Doubler(), nn.Sequential(Doubler()))
    add_hook_to_module(outer, Recorder("outer", events))
    add_hook_to_module(outer[0], Recorder("first", events))
    add_hook_to_module(outer[1][0], Recorder("deep", events))
    del events[:]
    remove_hook_from_module(outer, recurse=True)
    return [events, outer(torch.tensor([1.0])).tolist()]


def scenario_remove_hook_from_submodules_events():
    events = []
    outer = nn.Sequential(Doubler(), nn.Sequential(Doubler()))
    add_hook_to_module(outer[0], Recorder("first", events))
    add_hook_to_module(outer[1], Recorder("second", events))
    add_hook_to_module(outer[1][0], Recorder("deep", events))
    del events[:]
    remove_hook_from_submodules(outer)
    return [events, outer(torch.tensor([1.0])).tolist()]


def scenario_hook_raising_in_pre_forward():
    class Failing(ModelHook):
        def pre_forward(self, module, *args, **kwargs):
            raise ValueError("no forward today")

    module = Doubler()
    add_hook_to_module(module, Failing())
    module(torch.tensor([1.0]))


def scenario_align_hook_repr_int_device_and_list_skip_keys():
    return repr(AlignDevicesHook(execution_device=1, offload=True, skip_keys=["a", "b"]))


def scenario_align_hook_repr_torch_device():
    return repr(AlignDevicesHook(execution_device=torch.device("meta"), io_same_device=True, place_submodules=True))


def scenario_align_hook_offload_weights_map_names():
    model = Small()
    hook = AlignDevicesHook(execution_device="cpu", offload=True, place_submodules=True)
    hook.init_hook(model)
    return [sorted(hook.weights_map), devices(model)]


def scenario_align_hook_offload_buffers_weights_map_names():
    model = Small()
    hook = AlignDevicesHook(execution_device="cpu", offload=True, offload_buffers=True, place_submodules=True)
    hook.init_hook(model)
    return [sorted(hook.weights_map), devices(model)]


def scenario_align_hook_offload_devices_through_a_forward():
    linear = Small().linear
    hook = AlignDevicesHook(execution_device="cpu", offload=True)
    steps = [devices(linear)]
    hook.init_hook(linear)
    steps.append(devices(linear))
    hook.pre_forward(linear, torch.ones(1, 2))
    steps.append(devices(linear))
    hook.post_forward(linear, torch.ones(1, 2))
    steps.append(devices(linear))
    hook.detach_hook(linear)
    steps.append(devices(linear))
    return [steps, linear.weight.tolist(), linear.bias.tolist()]


def scenario_align_hook_offload_weights_map_missing_a_name():
    linear = Small().linear
    hook = AlignDevicesHook(execution_device="cpu", offload=True, weights_map={"weight": torch.zeros(2, 2)})
    add_hook_to_module(linear, hook)
    linear(torch.ones(1, 2))


def scenario_align_hook_pre_forward_nested_arguments_to_meta():
    hook = AlignDevicesHook(execution_device="meta", skip_keys=["skip"])
    data = {"skip": torch.ones(1), "move": torch.ones(1)}
    args, kwargs = hook.pre_forward(Doubler(), (torch.ones(1), [torch.ones(2), 5]), data=data, skip=torch.ones(1))
    return [
        str(args[0][0].device),
        str(args[0][1][0].device),
        args[0][1][1],
        str(kwargs["data"]["skip"].device),
        str(kwargs["data"]["move"].device),
        str(kwargs["skip"].device),
    ]


def scenario_align_hook_io_same_device_input_device_after_calls():
    hook = AlignDevicesHook(execution_device="cpu", io_same_device=True)
    seen = [str(hook.input_device)]
    hook.pre_forward(Doubler(), "no tensor")
    seen.append(str(hook.input_device))
    hook.pre_forward(Doubler(), torch.ones(1), other=torch.ones(1))
    seen.append(str(hook.input_device))
    hook.pre_forward(Doubler(), "no tensor")
    seen.append(str(hook.input_device))
    return seen


def scenario_attach_align_device_hook_offload_devices_and_output():
    model = Small().eval()
    steps = [devices(model)]
    attach_align_device_hook(model, execution_device="cpu", offload=True)
    steps.append(devices(model))
    output = model(torch.tensor([[1.0, 1.0]]))
    steps.append(devices(model))
    remove_hook_from_submodules(model)
    steps.append(devices(model))
    return [steps, [round(value, 4) for value in output.flatten().tolist()]]


def scenario_attach_align_device_hook_offload_buffers_devices():
    model = Small().eval()
    attach_align_device_hook(model, execution_device="cpu", offload=True, offload_buffers=True)
    before = devices(model)
    output = model(torch.tensor([[1.0, 1.0]]))
    remove_hook_from_submodules(model)
    return [before, devices(model), [round(value, 4) for value in output.flatten().tolist()]]


def scenario_attach_align_device_hook_twice_then_forward():
    model = Small().eval()
    attach_align_device_hook(model, execution_device="cpu")
    attach_align_device_hook(model, execution_device="cpu")
    output = model(torch.tensor([[1.0, 1.0]]))
    remove_hook_from_submodules(model)
    return [devices(model), [round(value, 4) for value in output.flatten().tolist()]]


def scenario_attach_align_device_hook_module_without_tensors():
    module = Doubler()
    result = attach_align_device_hook(module, execution_device="meta", offload=True)
    output = module(torch.tensor([1.0]))
    return [result, str(output.device), output.tolist()]


def scenario_cpu_offload_previous_model_on_meta_offload_calls():
    events = []
    previous = UserCpuOffloadHook(nn.Linear(1, 1).to("meta"), Recorder("previous", events))
    linear = Small().linear
    add_hook_to_module(linear, CpuOffload(execution_device="cpu", prev_module_hook=previous))
    linear(torch.ones(1, 2))
    linear(torch.ones(1, 2))
    return events


def scenario_cpu_offload_previous_model_on_cpu_offload_calls():
    events = []
    previous = UserCpuOffloadHook(nn.Linear(1, 1), Recorder("previous", events))
    linear = Small().linear
    add_hook_to_module(linear, CpuOffload(execution_device="cpu", prev_module_hook=previous))
    linear(torch.ones(1, 2))
    return events


def scenario_user_cpu_offload_hook_offload_and_remove_events():
    events = []
    module = Doubler()
    hook = Recorder("a", events)
    add_hook_to_module(module, hook)
    user_hook = UserCpuOffloadHook(module, hook)
    user_hook.offload()
    user_hook.remove()
    user_hook.remove()
    user_hook.offload()
    return events
