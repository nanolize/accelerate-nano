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
from collections import OrderedDict
from types import SimpleNamespace

import torch
from safetensors.torch import load_file
from torch import nn

from accelerate import Accelerator
from accelerate.utils import (
    compile_regions,
    convert_bytes,
    extract_model_from_parallel,
    get_model_tp_size,
    model_has_dtensor,
    save,
    set_seed,
    synchronize_rng_states,
)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 4, bias=False)

    def forward(self, x):
        return self.linear(x)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block(), Block()])
        self.head = nn.Linear(4, 2)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.head(x)


def scenario_convert_bytes_powers_of_1024():
    return [convert_bytes(1024**power) for power in range(8)]


def scenario_convert_bytes_one_below_each_unit():
    return [convert_bytes(1024**power - 1) for power in range(1, 7)]


def scenario_convert_bytes_fractions_and_negative_sizes():
    return [convert_bytes(size) for size in (0, 0.004, 0.005, 1.239, 1500.5, 2.5 * 1024**3, -1, -1024.5, True)]


def scenario_tp_size_string_value_and_dict_without_value():
    model = nn.Linear(2, 2)
    model.tp_size = "3"
    other = nn.Linear(2, 2)
    other.config = SimpleNamespace(distributed_config={"tp_size": None, "other": 1})
    return [get_model_tp_size(model), get_model_tp_size(other), get_model_tp_size(SimpleNamespace(config={}))]


def scenario_model_has_dtensor_plain_models():
    return [model_has_dtensor(nn.Linear(1, 1)), model_has_dtensor(nn.Identity()), model_has_dtensor(Net())]


def scenario_set_seed_same_seed_twice_python_draws():
    set_seed(1234)
    first = [random.randint(0, 1000) for _ in range(4)]
    set_seed(1234)
    second = [random.randint(0, 1000) for _ in range(4)]
    return [first, second, torch.randint(0, 1000, (4,)).tolist()]


def scenario_synchronize_rng_states_generator_type_without_generator():
    Accelerator(cpu=True)
    synchronize_rng_states(["torch", "generator"])


def scenario_synchronize_rng_states_unknown_type():
    Accelerator(cpu=True)
    synchronize_rng_states(["foo"])


def scenario_synchronize_rng_states_torch_twice_then_draw():
    Accelerator(cpu=True)
    torch.manual_seed(5)
    synchronize_rng_states(["torch"])
    synchronize_rng_states(["torch"])
    return torch.randint(0, 1000, (4,)).tolist()


def scenario_save_shared_tensors_safe_serialization(tmp_path):
    linear = nn.Linear(2, 2)
    state_dict = OrderedDict([("first.weight", linear.weight), ("second.weight", linear.weight), ("bias", linear.bias)])
    path = str(tmp_path / "shared.safetensors")
    save(state_dict, path, safe_serialization=True)
    return sorted(load_file(path))


def scenario_save_same_path_twice_keeps_the_last_object(tmp_path):
    path = tmp_path / "obj.bin"
    save({"step": 1}, path)
    save({"step": 2, "values": [1, 2]}, path)
    return torch.load(path, weights_only=True)


def scenario_extract_model_nested_data_parallel_module_types():
    model = extract_model_from_parallel(nn.DataParallel(nn.DataParallel(Net())))
    return [type(module).__name__ for module in model.modules()]


def scenario_compile_regions_state_dict_keys_and_module_types():
    compiled = compile_regions(Net(), backend="eager")
    unwrapped = extract_model_from_parallel(compiled, keep_torch_compile=False)
    return [
        list(compiled.state_dict()),
        [type(module).__name__ for module in compiled.modules()],
        [type(module).__name__ for module in unwrapped.modules()],
    ]
