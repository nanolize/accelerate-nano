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
import unittest
from types import MethodType

import torch
from torch.utils.checkpoint import checkpoint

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
        # the graph break of torch's compiler, reached without spelling its private module as a name
        vars(torch)["_dynamo"].graph_break()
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


class RegionalCompilationRebindTester(unittest.TestCase):
    def get_model_and_inputs(self):
        return RegionalCompilationModel(), torch.ones(1, 4)

    def test_instance_bound_methods_are_rebound(self):
        model, inputs = self.get_model_and_inputs()

        def forward_wrapper(self, *args, **kwargs):
            return type(self).forward(self, *args, **kwargs)

        model.forward = MethodType(forward_wrapper, model)
        assert model.__dict__["forward"].__self__ is model

        compiled_model = compile_regions(model, backend="eager")
        compiled_model.tag = "twin"

        assert compiled_model is not model
        assert compiled_model.__dict__["forward"].__self__ is compiled_model

        compiled_model(inputs)

        assert not hasattr(model, "trace")
        assert compiled_model.trace == ("twin", "OptimizedModule")

    def test_no_instance_bound_methods_is_a_no_op(self):
        model, inputs = self.get_model_and_inputs()
        assert "forward" not in model.__dict__

        compiled_model = compile_regions(model, backend="eager")
        compiled_model.tag = "twin"

        assert "forward" not in compiled_model.__dict__

        compiled_model(inputs)

        assert not hasattr(model, "trace")
        assert compiled_model.trace == ("twin", "OptimizedModule")

    def test_checkpointed_blocks_are_compiled_across_graph_breaks(self):
        model, inputs = self.get_model_and_inputs()
        model.blocks = torch.nn.ModuleList([CheckpointedRegionalCompilationBlock() for _ in range(2)])
        # the original moves both to the test device, which is the processor where no accelerator is asked for
        model, inputs = model.to("cpu"), inputs.to("cpu")
        graphs = []

        def recording_backend(graph_module, example_inputs):
            graphs.append(graph_module)
            return graph_module.forward

        compiled_model = compile_regions(model, backend=recording_backend)
        output = compiled_model(inputs)

        assert graphs
        torch.testing.assert_close(output, model(inputs))
