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
import warnings
from collections import UserDict, namedtuple

import pytest
import torch

from accelerate.state import PartialState
from accelerate.utils import (
    CannotPadNestedTensorWarning,
    gather,
    gather_object,
    pad_across_processes,
    pad_input_tensors,
)


Pair = namedtuple("Pair", "a b")


@pytest.fixture(autouse=True)
def initialized_state():
    # The operations read the state of the current process, which is a single one here.
    PartialState()


def test_gather_in_a_single_process_returns_the_data():
    result = gather(torch.tensor([1, 2]))
    assert result.tolist() == [1, 2]
    assert result.dtype == torch.int64

    data = {"a": [torch.tensor(1.5)], "b": (torch.tensor([[1, 2], [3, 4]]),), "c": "text"}
    result = gather(data)
    assert isinstance(result, dict)
    assert list(result.keys()) == ["a", "b", "c"]
    assert isinstance(result["a"], list)
    assert result["a"][0].tolist() == 1.5
    assert isinstance(result["b"], tuple)
    assert result["b"][0].tolist() == [[1, 2], [3, 4]]
    assert result["c"] == "text"


def test_gather_accepts_tensor_keyword_and_scalars():
    result = gather(tensor=torch.tensor(3))
    assert result.tolist() == 3
    assert tuple(result.shape) == ()


def test_gather_object_in_a_single_process_returns_the_object():
    assert gather_object([1, "a", {"k": 2}]) == [1, "a", {"k": 2}]
    assert gather_object([]) == []
    assert gather_object("abc") == "abc"
    assert gather_object(None) is None


def test_pad_across_processes_in_a_single_process_keeps_values():
    result = pad_across_processes(torch.tensor([[1, 2], [3, 4]]))
    assert result.tolist() == [[1, 2], [3, 4]]

    data = {
        "a": torch.tensor([1]),
        "b": (torch.tensor([[2.0, 3.0]]),),
        "c": Pair(torch.tensor([4, 5]), torch.tensor(6)),
    }
    result = pad_across_processes(data, dim=1, pad_index=-100, pad_first=True)
    assert isinstance(result, dict)
    assert list(result.keys()) == ["a", "b", "c"]
    assert result["a"].tolist() == [1]
    assert isinstance(result["b"], tuple)
    assert result["b"][0].tolist() == [[2.0, 3.0]]
    assert isinstance(result["c"], Pair)
    assert result["c"].a.tolist() == [4, 5]
    assert result["c"].b.tolist() == 6


def test_pad_across_processes_dim_on_each_side_of_the_bounds():
    tensor = torch.tensor([[1, 2, 3], [4, 5, 6]])
    for dim in (-3, -2, -1, 0, 1, 2):
        result = pad_across_processes(tensor, dim=dim, pad_index=9)
        assert tuple(result.shape) == (2, 3)
        assert result.tolist() == [[1, 2, 3], [4, 5, 6]]

    # A tensor without dimensions is out of bounds for every dim.
    assert pad_across_processes(torch.tensor(5)).tolist() == 5


def test_pad_across_processes_empty_containers():
    assert pad_across_processes([]) == []
    assert pad_across_processes({}) == {}


def test_pad_across_processes_rejects_non_tensors():
    with pytest.raises(TypeError, match=r"Unsupported types \(<class 'str'>\)"):
        pad_across_processes([torch.tensor([1]), "a"])
    with pytest.raises(TypeError, match=r"Unsupported types \(<class 'int'>\)"):
        pad_across_processes(5)


def test_pad_across_processes_warns_for_nested_tensors_and_leaves_them():
    assert issubclass(CannotPadNestedTensorWarning, UserWarning)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nested = torch.nested.nested_tensor([[1, 2, 3], [1], [1, 2]])

    with pytest.warns(CannotPadNestedTensorWarning) as record:
        result = pad_across_processes({"nested": nested, "plain": torch.tensor([7, 8])})

    messages = [str(w.message) for w in record if issubclass(w.category, CannotPadNestedTensorWarning)]
    assert messages == ["Cannot pad nested tensors without more information. Leaving unprocessed."]
    assert result["nested"].is_nested
    assert [t.tolist() for t in result["nested"].unbind()] == [[1, 2, 3], [1], [1, 2]]
    assert result["plain"].tolist() == [7, 8]


def test_pad_across_processes_does_not_warn_for_regular_tensors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", CannotPadNestedTensorWarning)
        result = pad_across_processes([torch.tensor([1, 2])])
    assert isinstance(result, list)
    assert result[0].tolist() == [1, 2]


@pytest.mark.parametrize(
    "batch_size, num_processes, expected",
    [
        (1, 2, 2),
        (3, 2, 4),
        (4, 3, 6),
        (3, 4, 4),
        (4, 6, 6),
        (1, 6, 6),
        (2, 6, 6),
        (61, 6, 66),
        (1, 1, 1),
        (4, 2, 4),
    ],
)
def test_pad_input_tensors_sizes_and_zero_padding(batch_size, num_processes, expected):
    batch = torch.arange(1, batch_size * 2 + 1).reshape(batch_size, 2)
    result = pad_input_tensors(batch, batch_size, num_processes)

    assert tuple(result.shape) == (expected, 2)
    assert result.dtype == batch.dtype
    # The inputs come first, the added rows are zeros.
    assert result[:batch_size].tolist() == batch.tolist()
    assert result[batch_size:].tolist() == [[0, 0]] * (expected - batch_size)
    # The input is not modified.
    assert tuple(batch.shape) == (batch_size, 2)


def test_pad_input_tensors_nested_structure_keeps_types_and_dtypes():
    data = {
        "a": torch.tensor([[1.5, 2.5]]),
        "b": [torch.tensor([7], dtype=torch.int16)],
        "c": Pair(torch.tensor([True]), UserDict({"d": torch.tensor([[[3]]])})),
    }
    result = pad_input_tensors(data, 1, 3)

    assert isinstance(result, dict)
    assert list(result.keys()) == ["a", "b", "c"]
    assert result["a"].tolist() == [[1.5, 2.5], [0.0, 0.0], [0.0, 0.0]]
    assert result["a"].dtype == torch.float32
    assert isinstance(result["b"], list)
    assert result["b"][0].tolist() == [7, 0, 0]
    assert result["b"][0].dtype == torch.int16
    assert isinstance(result["c"], Pair)
    assert result["c"].a.tolist() == [True, False, False]
    assert result["c"].a.dtype == torch.bool
    assert isinstance(result["c"].b, UserDict)
    assert result["c"].b["d"].tolist() == [[[3]], [[0]], [[0]]]


def test_pad_input_tensors_rejects_non_tensors():
    with pytest.raises(TypeError, match=r"Unsupported types \(<class 'str'>\)"):
        pad_input_tensors([torch.tensor([1]), "x"], 1, 2)
    with pytest.raises(TypeError, match=r"Unsupported types \(<class 'int'>\)"):
        pad_input_tensors(3, 1, 2)
