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

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn

from accelerate import Accelerator
from accelerate.utils import (
    compile_regions,
    compile_regions_fsdp2,
    extract_model_from_parallel,
    get_model_tp_size,
    save,
    set_seed,
    synchronize_rng_states,
)


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2)

    def forward(self, x):
        out = self.linear(x)
        return {"out": out, "inner_dtype": str(out.dtype), "autocast": torch.is_autocast_enabled("cpu")}


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2, bias=False)

    def forward(self, x):
        return self.linear(x)


class Wrapper(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.module = inner

    def forward(self, x):
        return self.module(x)


def prepared_probe():
    model = Probe()
    Accelerator(mixed_precision="bf16", cpu=True).prepare_model(model)
    return model


def observed(model):
    result = model(torch.ones(1, 2))
    return [str(result["out"].dtype), result["inner_dtype"], result["autocast"]]


def type_names(module):
    return [type(child).__name__ for child in module.modules()]


def scenario_fp32_wrapper_kept_then_removed_then_removed_again():
    model = prepared_probe()
    shown = [observed(extract_model_from_parallel(model))]
    shown.append(observed(extract_model_from_parallel(model, keep_fp32_wrapper=False)))
    shown.append(observed(extract_model_from_parallel(model, keep_fp32_wrapper=False)))
    return shown


def scenario_fp32_wrapper_removed_inside_data_parallel_and_compile():
    model = prepared_probe()
    compiled = torch.compile(nn.DataParallel(model), backend="eager")
    result = extract_model_from_parallel(compiled, keep_fp32_wrapper=False)
    return [type_names(result), observed(model)]


def scenario_fp32_wrapper_removed_from_unprepared_model():
    model = Probe()
    result = extract_model_from_parallel(model, keep_fp32_wrapper=False)
    return [type_names(result), observed(result)]


def scenario_extract_recursive_data_parallel_children():
    model = nn.Sequential(nn.DataParallel(nn.Linear(2, 2)), Wrapper(nn.DataParallel(nn.ReLU())), nn.Linear(2, 1))
    kept = type_names(extract_model_from_parallel(nn.DataParallel(model)))
    unwrapped = extract_model_from_parallel(nn.DataParallel(model), recursive=True)
    return [kept, type_names(unwrapped), list(unwrapped.state_dict())]


def scenario_extract_model_with_only_a_compiled_child():
    model = nn.Sequential(nn.Linear(2, 2), torch.compile(nn.Linear(2, 1), backend="eager"))
    return [
        type_names(extract_model_from_parallel(model)),
        type_names(extract_model_from_parallel(model, keep_torch_compile=False)),
        type_names(extract_model_from_parallel(nn.DataParallel(model), keep_torch_compile=False)),
    ]


def scenario_compile_regions_empty_module_list():
    compiled = compile_regions(nn.ModuleList(), backend="eager")
    return [type_names(compiled), type_names(extract_model_from_parallel(compiled, keep_torch_compile=False))]


def scenario_compile_regions_module_list_of_different_classes():
    blocks = nn.ModuleList([Block(), nn.Linear(2, 2)])
    compiled = compile_regions(blocks, backend="eager")
    return [type_names(compiled), list(compiled.state_dict())]


def scenario_compile_regions_single_block_list_inside_sequential():
    model = nn.Sequential(nn.ModuleList([Block()]), nn.Linear(2, 2))
    compiled = compile_regions(model, backend="eager")
    return [type_names(compiled), type_names(model), list(compiled.state_dict())]


def scenario_compile_regions_fsdp2_nested_lists_keep_module_types():
    model = nn.Sequential(nn.ModuleList([Block(), Block()]), nn.Sequential(nn.ModuleList([Block()]), nn.ReLU()))
    result = compile_regions_fsdp2(model, backend="eager")
    return [result == model, type_names(result), result[0][0](torch.ones(1, 2)).shape == (1, 2)]


def scenario_tp_size_zero_and_config_object():
    model = nn.Linear(2, 2)
    model.tp_size = 0
    model.config = SimpleNamespace(distributed_config={"tp_size": 4})
    other = nn.Linear(2, 2)
    other.tp_size = None
    other.config = SimpleNamespace(distributed_config=SimpleNamespace(tp_size=8))
    empty = nn.Linear(2, 2)
    empty.config = SimpleNamespace(distributed_config={})
    return [get_model_tp_size(model), get_model_tp_size(other), get_model_tp_size(empty)]


def scenario_set_seed_device_specific_in_one_process():
    Accelerator(cpu=True)
    set_seed(41, device_specific=True)
    shown = [random.randint(0, 1000), int(np.random.randint(0, 1000)), torch.randint(0, 1000, (2,)).tolist()]
    set_seed(41)
    shown.append([random.randint(0, 1000), int(np.random.randint(0, 1000)), torch.randint(0, 1000, (2,)).tolist()])
    return shown


def scenario_synchronize_rng_states_generator_then_draw():
    Accelerator(cpu=True)
    generator = torch.Generator()
    generator.manual_seed(7)
    torch.manual_seed(3)
    synchronize_rng_states(["generator", "torch", "generator"], generator=generator)
    return [torch.randint(0, 1000, (3,), generator=generator).tolist(), torch.randint(0, 1000, (3,)).tolist()]


def scenario_save_empty_ordered_dict_safe_serialization(tmp_path):
    path = str(tmp_path / "empty.safetensors")
    save(OrderedDict(), path, safe_serialization=True)
    return load_file(path)


def scenario_save_tensor_and_nested_structure(tmp_path):
    path = tmp_path / "nested.bin"
    save({"tensor": torch.arange(3), "nested": [1, {"a": 2.5}], "text": "x"}, path, save_on_each_node=True)
    loaded = torch.load(path, weights_only=True)
    return [loaded["tensor"].tolist(), loaded["nested"], loaded["text"]]


def scenario_save_string_instead_of_tensors_safe_serialization(tmp_path):
    save(OrderedDict([("weight", "not a tensor")]), str(tmp_path / "bad.safetensors"), safe_serialization=True)
