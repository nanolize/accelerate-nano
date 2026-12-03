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

# Stands for tests/test_compile.py::RegionalCompilationRebindTester::
# test_checkpointed_blocks_with_hooks_preserve_eval_state, with what it needs of its file.
import torch
from torch.utils.checkpoint import checkpoint

from accelerate.hooks import ModelHook, add_hook_to_module
from accelerate.utils import compile_regions


class RegionalCompilationBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4, bias=False)

    def forward(self, x):
        return self.linear(x)


class CheckpointedRegionalCompilationBlock(RegionalCompilationBlock):
    # Same structure as transformers' `GradientCheckpointingLayer`
    def __call__(self, *args, **kwargs):
        return checkpoint(super().__call__, *args, use_reentrant=False, **kwargs)

    def forward(self, x):
        x = self.linear(x)
        getattr(torch, "_dynamo").graph_break()  # noqa: B009
        return x.sin()


class RegionalCompilationModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([RegionalCompilationBlock(), RegionalCompilationBlock()])
        self.tag = "original"

    def forward(self, x):
        self.trace = (self.tag, type(self.blocks[0]).__name__)
        for block in self.blocks:
            x = block(x)
        return x


def test_checkpointed_blocks_with_hooks_preserve_eval_state():
    class Block(CheckpointedRegionalCompilationBlock):
        def forward(self, x):
            return super().forward(x) * (2 if self.training else 1)

    model, inputs = RegionalCompilationModel(), torch.ones(1, 4)
    model.blocks = torch.nn.ModuleList([Block(), Block()])
    for block in model.blocks:
        add_hook_to_module(block, ModelHook())
    expected = model.eval()(inputs)
    model.train()
    graphs = []

    def recording_backend(graph_module, example_inputs):
        graphs.append(graph_module)
        return graph_module.forward

    compiled_model = compile_regions(model, backend=recording_backend).eval()
    torch.testing.assert_close(compiled_model(inputs), expected)
    assert graphs
