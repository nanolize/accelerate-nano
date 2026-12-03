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
"""extract_model_from_parallel: the mixed precision wrapper that a prepared model's forward carries is kept or
removed (keep_fp32_wrapper), alone and together with a container or torch.compile, and a model of which only a
child is compiled is returned as it is."""

import pytest
import torch
from torch import nn

from accelerate import Accelerator
from accelerate.utils import extract_model_from_parallel
from accelerate.utils.other import extract_model_from_parallel as other_extract_model_from_parallel


class Probe(nn.Module):
    """Reports from inside its forward what the forward ran under."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2)

    def forward(self, x):
        out = self.linear(x)
        return {"out": out, "inner_dtype": str(out.dtype), "autocast": torch.is_autocast_enabled("cpu")}


class TwoLinears(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(2, 2)
        self.second = nn.Linear(2, 1)

    def forward(self, x):
        return self.second(self.first(x))


def prepared_probe():
    """A model as mixed precision training on the processor leaves it: its forward runs under autocast and its
    outputs are converted back to float32."""
    accelerator = Accelerator(mixed_precision="bf16", cpu=True)
    model = Probe()
    assert accelerator.prepare_model(model) == model
    return model


def observed(model):
    result = model(torch.ones(1, 2))
    return [str(result["out"].dtype), result["inner_dtype"], result["autocast"]]


WRAPPED = ["torch.float32", "torch.bfloat16", True]
PLAIN = ["torch.float32", "torch.float32", False]


@pytest.mark.parametrize("extract", [extract_model_from_parallel, other_extract_model_from_parallel])
def test_fp32_wrapper_is_kept_by_default_and_removed_on_request(extract):
    model = prepared_probe()
    assert observed(model) == WRAPPED

    # default and explicit True: the forward still runs in mixed precision
    assert extract(model) == model
    assert observed(model) == WRAPPED
    assert extract(model, keep_fp32_wrapper=True) == model
    assert observed(model) == WRAPPED

    removed = extract(model, keep_fp32_wrapper=False)
    assert removed == model
    assert observed(removed) == PLAIN


def test_fp32_wrapper_removal_repeated_and_followed_by_a_default_call():
    model = prepared_probe()
    expected = model.linear(torch.ones(1, 2)).tolist()

    first = extract_model_from_parallel(model, keep_fp32_wrapper=False)
    assert observed(first) == PLAIN
    # nothing is left to remove: a second removal and a later default call change nothing
    second = extract_model_from_parallel(first, keep_fp32_wrapper=False)
    assert second == model
    assert observed(second) == PLAIN
    assert extract_model_from_parallel(second) == model
    assert observed(model) == PLAIN
    assert model(torch.ones(1, 2))["out"].tolist() == expected


def test_fp32_wrapper_removal_leaves_a_model_that_was_never_prepared_alone():
    torch.manual_seed(0)
    model = Probe()
    inputs = torch.tensor([[1.0, -2.0]])
    before = model(inputs)["out"].tolist()

    result = extract_model_from_parallel(model, keep_fp32_wrapper=False)

    assert result == model
    assert observed(result) == PLAIN
    assert result(inputs)["out"].tolist() == before
    assert list(result.state_dict()) == ["linear.weight", "linear.bias"]


def test_fp32_wrapper_is_removed_from_the_model_inside_a_container():
    kept_model = prepared_probe()
    assert extract_model_from_parallel(nn.DataParallel(kept_model)) == kept_model
    assert observed(kept_model) == WRAPPED

    model = prepared_probe()
    result = extract_model_from_parallel(nn.DataParallel(nn.DataParallel(model)), keep_fp32_wrapper=False)
    assert result == model
    assert observed(result) == PLAIN


def test_fp32_wrapper_removal_with_a_compiled_model_keeps_or_drops_the_compilation():
    model = prepared_probe()
    compiled = torch.compile(model, backend="eager")

    kept = extract_model_from_parallel(compiled, keep_fp32_wrapper=False)
    assert kept == compiled
    assert type(kept).__name__ == "OptimizedModule"
    assert kept.get_submodule("_orig_mod") == model
    # the wrapper is gone from the model the compiled one holds
    assert observed(model) == PLAIN

    other = prepared_probe()
    dropped = extract_model_from_parallel(
        torch.compile(other, backend="eager"), keep_fp32_wrapper=False, keep_torch_compile=False
    )
    assert dropped == other
    assert type(dropped).__name__ == "Probe"
    assert observed(dropped) == PLAIN

    untouched = prepared_probe()
    still_compiled = extract_model_from_parallel(torch.compile(untouched, backend="eager"), keep_torch_compile=False)
    assert still_compiled == untouched
    assert observed(untouched) == WRAPPED


@pytest.mark.parametrize("keep_torch_compile", [True, False])
def test_model_with_only_a_compiled_child_is_returned_with_that_child_still_compiled(keep_torch_compile):
    torch.manual_seed(0)
    model = TwoLinears()
    inputs = torch.tensor([[0.5, -1.0], [2.0, 3.0]])
    expected = model(inputs)
    second = model.second
    model.second = torch.compile(second, backend="eager")

    extracted = extract_model_from_parallel(model, keep_torch_compile=keep_torch_compile)

    assert extracted == model
    assert [type(module).__name__ for module in extracted.modules()] == [
        "TwoLinears",
        "Linear",
        "OptimizedModule",
        "Linear",
    ]
    assert extracted.second.get_submodule("_orig_mod") == second
    assert list(extracted.state_dict()) == [
        "first.weight",
        "first.bias",
        "second._orig_mod.weight",
        "second._orig_mod.bias",
    ]
    torch.testing.assert_close(extracted(inputs), expected)


@pytest.mark.parametrize("keep_torch_compile", [True, False])
def test_container_around_a_model_with_a_compiled_child_is_removed(keep_torch_compile):
    model = TwoLinears()
    model.first = torch.compile(model.first, backend="eager")

    extracted = extract_model_from_parallel(nn.DataParallel(model), keep_torch_compile=keep_torch_compile)

    assert extracted == model
    assert type(extracted).__name__ == "TwoLinears"
    assert type(extracted.first).__name__ == "OptimizedModule"
    assert type(extracted.second).__name__ == "Linear"
