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
import pytest
import torch
from torch import nn

from accelerate.utils import compile_regions, compile_regions_fsdp2, extract_model_from_parallel
from accelerate.utils.other import extract_model_from_parallel as other_extract_model_from_parallel


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 4, bias=False)

    def forward(self, x):
        return self.linear(x)


class Net(nn.Module):
    def __init__(self, blocks=3):
        super().__init__()
        self.blocks = nn.ModuleList([Block() for _ in range(blocks)])
        self.head = nn.Linear(4, 2)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.head(x)


class Wrapper(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.module = inner

    def forward(self, x):
        return self.module(x)


def type_names(modules):
    return [type(module).__name__ for module in modules]


@pytest.mark.parametrize("extract", [extract_model_from_parallel, other_extract_model_from_parallel])
def test_extract_model_unwraps_data_parallel_also_when_nested(extract):
    model = Net()
    assert extract(nn.DataParallel(model)) == model
    assert extract(nn.DataParallel(nn.DataParallel(model))) == model
    assert type_names(extract(nn.DataParallel(model)).modules())[0] == "Net"


def test_extract_model_returns_a_model_without_container_as_it_is():
    model = Net()
    assert extract_model_from_parallel(model) == model
    assert list(model.state_dict()) == [
        "blocks.0.linear.weight",
        "blocks.1.linear.weight",
        "blocks.2.linear.weight",
        "head.weight",
        "head.bias",
    ]


def test_extract_model_recursive_unwraps_module_attributes_and_children():
    inner = nn.Sequential(Wrapper(nn.Linear(2, 2)), nn.ReLU(), Wrapper(Wrapper(nn.Linear(2, 1))))
    kept = extract_model_from_parallel(Wrapper(inner))
    assert type_names(kept.modules()) == ["Wrapper", "Sequential", "Wrapper", "Linear", "ReLU", "Wrapper", "Wrapper", "Linear"]

    unwrapped = extract_model_from_parallel(Wrapper(inner), recursive=True)
    assert unwrapped == inner
    assert type_names(unwrapped.modules()) == ["Sequential", "Linear", "ReLU", "Linear"]
    assert list(unwrapped.state_dict()) == ["0.weight", "0.bias", "2.weight", "2.bias"]
    assert unwrapped(torch.ones(1, 2)).shape == (1, 1)


def test_extract_model_keeps_or_removes_torch_compile():
    model = Net()
    compiled = torch.compile(nn.DataParallel(model), backend="eager")

    kept = extract_model_from_parallel(compiled, keep_torch_compile=True)
    assert kept == compiled
    assert type_names(kept.modules())[:2] == ["OptimizedModule", "Net"]
    assert kept.get_submodule("_orig_mod") == model

    removed = extract_model_from_parallel(torch.compile(nn.DataParallel(model), backend="eager"), keep_torch_compile=False)
    assert removed == model


def test_compile_regions_compiles_repeated_blocks_and_the_rest_apart():
    torch.manual_seed(0)
    model = Net()
    inputs = torch.ones(1, 4)
    expected = model(inputs)

    compiled = compile_regions(model, backend="eager")

    assert compiled != model
    assert type(compiled).__name__ == "Net"
    assert type(compiled.blocks).__name__ == "ModuleList"
    assert type_names(compiled.blocks) == ["OptimizedModule"] * 3
    assert type(compiled.head).__name__ == "OptimizedModule"
    assert compiled.head.get_submodule("_orig_mod") == model.head
    # the model that was passed in keeps its own, uncompiled, children
    assert type_names(model.blocks) == ["Block"] * 3
    assert type(model.head).__name__ == "Linear"
    assert list(model.state_dict()) == [
        "blocks.0.linear.weight",
        "blocks.1.linear.weight",
        "blocks.2.linear.weight",
        "head.weight",
        "head.bias",
    ]
    torch.testing.assert_close(compiled(inputs), expected)

    # both share their parameters
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.fill_(1.0)
    assert compiled(inputs).tolist() == [[1.0, 1.0]]


def test_compile_regions_result_is_unwrapped_to_the_original_model():
    model = Net()
    compiled = compile_regions(model, backend="eager")
    assert extract_model_from_parallel(compiled, keep_torch_compile=False) == model
    assert extract_model_from_parallel(compiled, keep_torch_compile=True) == compiled
    assert extract_model_from_parallel(compiled) == compiled

    parallel = nn.DataParallel(model)
    compiled_parallel = compile_regions(parallel, backend="eager")
    assert extract_model_from_parallel(compiled_parallel, keep_torch_compile=False) == model


def test_compile_regions_compiles_a_module_without_repeated_blocks_as_a_whole():
    block = Block()
    compiled = compile_regions(block, backend="eager")
    assert type(compiled).__name__ == "OptimizedModule"
    assert compiled.get_submodule("_orig_mod") == block
    assert list(compiled.state_dict()) == ["_orig_mod.linear.weight"]
    inputs = torch.ones(2, 4)
    torch.testing.assert_close(compiled(inputs), block(inputs))

    # a list of different classes and an empty list are no repeated blocks
    assert type(compile_regions(nn.ModuleList([Block(), nn.ReLU()]), backend="eager")).__name__ == "OptimizedModule"
    assert type(compile_regions(nn.ModuleList(), backend="eager")).__name__ == "OptimizedModule"


def test_compile_regions_of_a_list_of_repeated_blocks_gives_a_list_of_compiled_blocks():
    blocks = nn.ModuleList([Block(), Block()])
    compiled = compile_regions(blocks, backend="eager")
    assert type(compiled).__name__ == "ModuleList"
    assert len(compiled) == 2
    assert type_names(compiled) == ["OptimizedModule", "OptimizedModule"]
    assert type_names(blocks) == ["Block", "Block"]
    assert extract_model_from_parallel(compiled, keep_torch_compile=False) == blocks


def test_compile_regions_passes_compile_arguments_to_the_backend():
    class LocalBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 4, bias=False)

        def forward(self, x):
            return self.linear(x).sin()

    torch.compiler.reset()
    graphs = []

    def recording_backend(graph_module, example_inputs):
        graphs.append(graph_module)
        return graph_module.forward

    model = nn.Sequential(nn.ModuleList([LocalBlock(), LocalBlock()])[0], LocalBlock())
    inputs = torch.ones(1, 4)
    expected = model(inputs)
    compiled = compile_regions(model, backend=recording_backend)
    assert graphs == []
    torch.testing.assert_close(compiled(inputs), expected)
    assert len(graphs) >= 1


def test_compile_regions_fsdp2_compiles_in_place_and_returns_the_module():
    class LocalBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 4, bias=False)

        def forward(self, x):
            return self.linear(x).cos()

    class LocalNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([LocalBlock(), LocalBlock()])
            self.head = nn.Linear(4, 2)

        def forward(self, x):
            for block in self.blocks:
                x = block(x)
            return self.head(x)

    torch.compiler.reset()
    graphs = []

    def recording_backend(graph_module, example_inputs):
        graphs.append(graph_module)
        return graph_module.forward

    model = LocalNet()
    inputs = torch.ones(1, 4)
    expected = model(inputs)
    assert graphs == []

    result = compile_regions_fsdp2(model, backend=recording_backend)

    assert result == model
    # no wrapper is put around the blocks or the rest of the model
    assert type_names(result.blocks) == ["LocalBlock", "LocalBlock"]
    assert type(result.head).__name__ == "Linear"
    assert list(result.state_dict()) == ["blocks.0.linear.weight", "blocks.1.linear.weight", "head.weight", "head.bias"]
    assert graphs == []
    torch.testing.assert_close(result(inputs), expected)
    # the blocks were compiled: calling the model hands graphs to the backend
    assert len(graphs) >= 1


def test_compile_regions_fsdp2_compiles_a_module_without_repeated_blocks_itself():
    class LocalLeaf(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 4, bias=False)

        def forward(self, x):
            return self.linear(x).tanh()

    torch.compiler.reset()
    graphs = []

    def recording_backend(graph_module, example_inputs):
        graphs.append(graph_module)
        return graph_module.forward

    leaf = LocalLeaf()
    inputs = torch.ones(1, 4)
    expected = leaf(inputs)
    result = compile_regions_fsdp2(leaf, backend=recording_backend)
    assert result == leaf
    assert type(result).__name__ == "LocalLeaf"
    torch.testing.assert_close(result(inputs), expected)
    assert len(graphs) >= 1
