# Copyright 2026 The HuggingFace Team. All rights reserved.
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
import inspect
import pickle
from collections import OrderedDict, UserDict, namedtuple

import pytest
import torch

from accelerate.utils import convert_outputs_to_fp32, convert_to_fp32, send_to_device


Pair = namedtuple("Pair", "a b")


class OnlyDevice:
    """An object whose `to` does not take `non_blocking`."""

    def __init__(self, name):
        self.name = name

    def to(self, device):
        return ("moved", self.name, str(device))


class WithNonBlocking:
    """An object whose `to` takes `non_blocking`."""

    def __init__(self, name):
        self.name = name

    def to(self, device, non_blocking=False):
        return ("moved", self.name, str(device), non_blocking)


def test_convert_to_fp32_converts_half_and_bfloat16_only():
    data = {
        "half": torch.tensor([1.5, -2.0], dtype=torch.float16),
        "bf16": torch.tensor([0.25], dtype=torch.bfloat16),
        "double": torch.tensor([1.0], dtype=torch.float64),
        "single": torch.tensor([3.0], dtype=torch.float32),
        "int": torch.tensor([1]),
        "text": "x",
        "nested": (torch.tensor(2.0, dtype=torch.half), None, [torch.tensor([[4.0]], dtype=torch.bfloat16)]),
    }
    result = convert_to_fp32(data)

    assert isinstance(result, dict)
    assert list(result.keys()) == ["half", "bf16", "double", "single", "int", "text", "nested"]
    assert result["half"].dtype == torch.float32
    assert result["half"].tolist() == [1.5, -2.0]
    assert result["bf16"].dtype == torch.float32
    assert result["bf16"].tolist() == [0.25]
    assert result["double"].dtype == torch.float64
    assert result["double"].tolist() == [1.0]
    assert result["single"].dtype == torch.float32
    assert result["single"].tolist() == [3.0]
    assert result["int"].dtype == torch.int64
    assert result["int"].tolist() == [1]
    assert result["text"] == "x"
    assert isinstance(result["nested"], tuple)
    assert result["nested"][0].dtype == torch.float32
    assert result["nested"][0].tolist() == 2.0
    assert result["nested"][1] is None
    assert isinstance(result["nested"][2], list)
    assert result["nested"][2][0].dtype == torch.float32
    assert result["nested"][2][0].tolist() == [[4.0]]
    # The input keeps its precision.
    assert data["half"].dtype == torch.float16
    assert data["bf16"].dtype == torch.bfloat16


def test_convert_to_fp32_bare_values_and_empty_containers():
    converted = convert_to_fp32(torch.tensor([0.5], dtype=torch.float16))
    assert converted.dtype == torch.float32
    assert converted.tolist() == [0.5]

    assert convert_to_fp32(4) == 4
    assert convert_to_fp32(None) is None
    assert convert_to_fp32([]) == []
    assert convert_to_fp32({}) == {}

    pair = convert_to_fp32(Pair(torch.tensor([1.0], dtype=torch.bfloat16), 2))
    assert isinstance(pair, Pair)
    assert pair.a.dtype == torch.float32
    assert pair.a.tolist() == [1.0]
    assert pair.b == 2


def test_convert_to_fp32_leaves_non_tensors_with_a_dtype():
    class Cache:
        dtype = torch.bfloat16

    cache = Cache()
    output = convert_to_fp32({"logits": torch.zeros([1], dtype=torch.bfloat16), "cache": cache})
    assert output["logits"].dtype == torch.float32
    assert isinstance(output["cache"], Cache)
    assert output["cache"].dtype == torch.bfloat16


def test_convert_outputs_to_fp32_converts_what_the_function_returns():
    calls = []

    def model_forward(x, scale=1):
        calls.append((x.dtype, scale))
        return {"out": x * scale, "count": 3, "ints": torch.tensor([1, 2])}

    forward = convert_outputs_to_fp32(model_forward)
    assert callable(forward)

    result = forward(torch.tensor([1.5], dtype=torch.float16), scale=2)
    assert calls == [(torch.float16, 2)]
    assert list(result.keys()) == ["out", "count", "ints"]
    assert result["out"].dtype == torch.float32
    assert result["out"].tolist() == [3.0]
    assert result["count"] == 3
    assert result["ints"].dtype == torch.int64
    assert result["ints"].tolist() == [1, 2]

    # A second call goes through the function again, with positional arguments.
    result = forward(torch.tensor([0.5, 1.0], dtype=torch.bfloat16), 4)
    assert calls == [(torch.float16, 2), (torch.bfloat16, 4)]
    assert result["out"].dtype == torch.float32
    assert result["out"].tolist() == [2.0, 4.0]


def test_convert_outputs_to_fp32_can_be_unwrapped_to_the_original_function():
    def model_forward(x):
        return x

    forward = convert_outputs_to_fp32(model_forward)
    assert inspect.unwrap(forward) == model_forward
    assert inspect.unwrap(forward)(torch.tensor([1.0], dtype=torch.float16)).dtype == torch.float16

    # The wrapped object converts the outputs as well.
    wrapped = forward.__wrapped__
    converted = wrapped(torch.tensor([1.0], dtype=torch.float16))
    assert converted.dtype == torch.float32
    assert converted.tolist() == [1.0]


def test_convert_outputs_to_fp32_wrapped_forward_cannot_be_pickled():
    def model_forward(x):
        return x

    forward = convert_outputs_to_fp32(model_forward)
    with pytest.raises(pickle.PicklingError) as excinfo:
        pickle.dumps(forward.__wrapped__)
    assert str(excinfo.value) == (
        "Cannot pickle a prepared model with automatic mixed precision, please unwrap the model with "
        "`Accelerator.unwrap_model(model)` before pickling it."
    )


def test_send_to_device_moves_tensors_in_nested_structures_to_cpu():
    data = OrderedDict(
        [
            ("x", torch.tensor([1.5], dtype=torch.float64)),
            ("y", Pair([torch.tensor([1, 2])], (torch.tensor(True), "s"))),
            ("z", None),
        ]
    )
    result = send_to_device(data, "cpu")

    assert isinstance(result, OrderedDict)
    assert list(result.keys()) == ["x", "y", "z"]
    assert result["x"].device == torch.device("cpu")
    assert result["x"].dtype == torch.float64
    assert result["x"].tolist() == [1.5]
    assert isinstance(result["y"], Pair)
    assert isinstance(result["y"].a, list)
    assert result["y"].a[0].tolist() == [1, 2]
    assert result["y"].a[0].device == torch.device("cpu")
    assert isinstance(result["y"].b, tuple)
    assert result["y"].b[0].tolist() is True
    assert result["y"].b[1] == "s"
    assert result["z"] is None


def test_send_to_device_leaves_objects_without_to_unchanged():
    assert send_to_device([1, "a", None, 2.5], "cpu") == [1, "a", None, 2.5]
    assert send_to_device("abc", "cpu") == "abc"
    assert send_to_device(7, torch.device("cpu")) == 7
    assert send_to_device([], "cpu") == []
    assert send_to_device((), "cpu") == ()
    assert send_to_device({}, "cpu") == {}


def test_send_to_device_calls_to_on_objects_that_have_it():
    # `non_blocking` is passed when `to` accepts it.
    assert send_to_device(WithNonBlocking("m"), "cpu") == ("moved", "m", "cpu", False)
    assert send_to_device(WithNonBlocking("m"), "cpu", non_blocking=True) == ("moved", "m", "cpu", True)
    assert send_to_device(WithNonBlocking("m"), torch.device("cpu")) == ("moved", "m", "cpu", False)
    # And `to` is called with the device alone when it does not.
    assert send_to_device(OnlyDevice("o"), "cpu") == ("moved", "o", "cpu")
    assert send_to_device(OnlyDevice("o"), "cpu", non_blocking=True) == ("moved", "o", "cpu")

    result = send_to_device(Pair(OnlyDevice("p"), [WithNonBlocking("q"), 3]), "cpu", non_blocking=True)
    assert isinstance(result, Pair)
    assert result == Pair(("moved", "p", "cpu"), [("moved", "q", "cpu", True), 3])


def test_send_to_device_skip_keys_as_string_and_as_list():
    data = {"a": WithNonBlocking("a"), "skip": WithNonBlocking("skip"), "n": [WithNonBlocking("n")]}

    result = send_to_device(data, "cpu", skip_keys="skip")
    assert list(result.keys()) == ["a", "skip", "n"]
    assert result["a"] == ("moved", "a", "cpu", False)
    assert isinstance(result["skip"], WithNonBlocking)
    assert result["skip"].name == "skip"
    assert result["n"] == [("moved", "n", "cpu", False)]

    result = send_to_device(data, "cpu", skip_keys=["a", "n"])
    assert isinstance(result["a"], WithNonBlocking)
    assert result["a"].name == "a"
    assert result["skip"] == ("moved", "skip", "cpu", False)
    assert isinstance(result["n"], list)
    assert isinstance(result["n"][0], WithNonBlocking)

    # Without skip_keys everything is moved.
    result = send_to_device(data, "cpu")
    assert result == {
        "a": ("moved", "a", "cpu", False),
        "skip": ("moved", "skip", "cpu", False),
        "n": [("moved", "n", "cpu", False)],
    }


def test_send_to_device_skip_keys_apply_to_nested_mappings():
    data = UserDict(
        {"a": {"b": WithNonBlocking("inner-b"), "c": WithNonBlocking("inner-c")}, "b": WithNonBlocking("b")}
    )
    result = send_to_device(data, "cpu", skip_keys=["b"])

    assert isinstance(result, UserDict)
    assert isinstance(result["b"], WithNonBlocking)
    assert result["b"].name == "b"
    assert isinstance(result["a"], dict)
    assert isinstance(result["a"]["b"], WithNonBlocking)
    assert result["a"]["b"].name == "inner-b"
    assert result["a"]["c"] == ("moved", "inner-c", "cpu", False)
