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
from collections import OrderedDict, UserDict, namedtuple

import pytest
import torch

from accelerate.utils import (
    concatenate,
    find_batch_size,
    find_device,
    honor_type,
    listify,
    recursively_apply,
)
from accelerate.utils.operations import is_namedtuple


Pair = namedtuple("Pair", "a b")


def is_int(obj):
    return isinstance(obj, int)


def double(value):
    return value * 2


def add(value, offset, extra=0):
    return value + offset + extra


def test_is_namedtuple_tells_namedtuples_from_other_values():
    assert is_namedtuple(Pair(1, 2)) is True
    assert is_namedtuple((1, 2)) is False
    assert is_namedtuple(()) is False
    assert is_namedtuple([1, 2]) is False
    assert is_namedtuple({"a": 1}) is False
    assert is_namedtuple("ab") is False
    assert is_namedtuple(None) is False
    # The class is not an instance of tuple.
    assert is_namedtuple(Pair) is False


def test_honor_type_rebuilds_list_tuple_and_namedtuple():
    doubled = honor_type([1, 2, 3], (x * 2 for x in (1, 2, 3)))
    assert isinstance(doubled, list)
    assert doubled == [2, 4, 6]

    letters = honor_type((1, 2), (c for c in "ab"))
    assert isinstance(letters, tuple)
    assert letters == ("a", "b")

    pair = honor_type(Pair(1, 2), (x * 2 for x in (1, 2)))
    assert isinstance(pair, Pair)
    assert pair == Pair(a=2, b=4)
    assert pair.a == 2
    assert pair.b == 4


def test_honor_type_with_empty_generator():
    empty_list = honor_type([1], iter(()))
    assert isinstance(empty_list, list)
    assert empty_list == []

    empty_tuple = honor_type((1,), iter(()))
    assert isinstance(empty_tuple, tuple)
    assert empty_tuple == ()


def test_honor_type_namedtuple_with_too_few_items_is_rejected():
    with pytest.raises(TypeError):
        honor_type(Pair(1, 2), iter([1]))


def test_recursively_apply_passes_args_and_keeps_structure():
    data = {"a": [torch.tensor(1), (torch.tensor(2), "s")], "b": Pair(torch.tensor([3]), None)}
    result = recursively_apply(add, data, 10, extra=100)

    assert isinstance(result, dict)
    assert list(result.keys()) == ["a", "b"]
    assert isinstance(result["a"], list)
    assert len(result["a"]) == 2
    assert result["a"][0].tolist() == 111
    assert isinstance(result["a"][1], tuple)
    assert len(result["a"][1]) == 2
    assert result["a"][1][0].tolist() == 112
    # Objects that are not tensors are left unchanged by default.
    assert result["a"][1][1] == "s"
    assert isinstance(result["b"], Pair)
    assert result["b"].a.tolist() == [113]
    assert result["b"].b is None
    # The input is not modified.
    assert data["a"][0].tolist() == 1
    assert data["b"].a.tolist() == [3]


def test_recursively_apply_on_a_bare_leaf_and_on_empty_containers():
    assert recursively_apply(double, torch.tensor([1, 2])).tolist() == [2, 4]
    assert recursively_apply(double, 3) == 3
    assert recursively_apply(double, None) is None
    assert recursively_apply(double, []) == []
    assert recursively_apply(double, ()) == ()
    assert recursively_apply(double, {}) == {}


def test_recursively_apply_with_custom_test_type():
    result = recursively_apply(double, [1, "a", 2.5, [3], {"k": 4}], test_type=is_int)
    assert result == [2, "a", 2.5, [6], {"k": 8}]
    # A tensor is not selected by the custom predicate and is left alone.
    untouched = recursively_apply(double, [torch.tensor([5])], test_type=is_int)
    assert untouched[0].tolist() == [5]


def test_recursively_apply_keeps_mapping_types_and_key_order():
    ordered = recursively_apply(double, OrderedDict([("b", torch.tensor(1)), ("a", torch.tensor(2))]))
    assert isinstance(ordered, OrderedDict)
    assert list(ordered.keys()) == ["b", "a"]
    assert ordered["b"].tolist() == 2
    assert ordered["a"].tolist() == 4

    user_dict = recursively_apply(double, UserDict({"x": torch.tensor([1.5])}))
    assert isinstance(user_dict, UserDict)
    assert list(user_dict.keys()) == ["x"]
    assert user_dict["x"].tolist() == [3.0]


def test_recursively_apply_error_on_other_type_names_type_function_and_predicate():
    with pytest.raises(TypeError) as excinfo:
        recursively_apply(double, {"k": [1, "a"]}, test_type=is_int, error_on_other_type=True)
    assert str(excinfo.value) == (
        "Unsupported types (<class 'str'>) passed to `double`. Only nested list/tuple/dicts of "
        "objects that are valid for `is_int` should be passed."
    )

    with pytest.raises(TypeError) as excinfo:
        recursively_apply(double, None, error_on_other_type=True)
    assert str(excinfo.value) == (
        "Unsupported types (<class 'NoneType'>) passed to `double`. Only nested list/tuple/dicts of "
        "objects that are valid for `is_torch_tensor` should be passed."
    )

    # Nothing is raised when every leaf is accepted.
    assert recursively_apply(double, (1, [2]), test_type=is_int, error_on_other_type=True) == (2, [4])


def test_listify_converts_nested_tensors_to_python_values():
    data = {
        "floats": torch.tensor([1.5, 2.5]),
        "nested": (torch.tensor(3), "x", None),
        "bools": torch.tensor([[True, False]]),
        "pair": Pair(torch.tensor([[1, 2], [3, 4]]), 7),
    }
    result = listify(data)
    assert result == {
        "floats": [1.5, 2.5],
        "nested": (3, "x", None),
        "bools": [[True, False]],
        "pair": Pair([[1, 2], [3, 4]], 7),
    }
    assert isinstance(result["nested"], tuple)
    assert isinstance(result["pair"], Pair)
    assert isinstance(result["floats"], list)


def test_listify_edge_tensors():
    assert listify(torch.zeros(0)) == []
    assert listify(torch.tensor(4)) == 4
    # bfloat16 values are returned as regular floats.
    assert listify(torch.tensor([1.5, 0.25], dtype=torch.bfloat16)) == [1.5, 0.25]
    # Tensors that require grad are detached.
    assert listify(torch.tensor([1.0, -2.0], requires_grad=True)) == [1.0, -2.0]
    # Non tensors are returned unchanged.
    assert listify(5) == 5
    assert listify(["a", [1]]) == ["a", [1]]


def test_find_batch_size_uses_first_dimension_of_first_tensor():
    assert find_batch_size(torch.zeros(3, 2)) == 3
    assert find_batch_size(torch.zeros(0, 4)) == 0
    assert find_batch_size([torch.zeros(4, 2), torch.zeros(3)]) == 4
    assert find_batch_size((torch.zeros(2),)) == 2
    assert find_batch_size({"x": (torch.zeros(7, 2),), "y": torch.zeros(3)}) == 7
    assert find_batch_size(Pair(torch.zeros(6, 1), "ignored")) == 6
    assert find_batch_size(UserDict({"x": [torch.zeros(5)]})) == 5


def test_find_batch_size_rejects_empty_containers():
    with pytest.raises(ValueError) as excinfo:
        find_batch_size([])
    assert str(excinfo.value) == "Cannot find the batch size from empty <class 'list'>."

    with pytest.raises(ValueError) as excinfo:
        find_batch_size(())
    assert str(excinfo.value) == "Cannot find the batch size from empty <class 'tuple'>."

    with pytest.raises(ValueError) as excinfo:
        find_batch_size({})
    assert str(excinfo.value) == "Cannot find the batch size from empty <class 'dict'>."

    # Only the first element is followed, so an empty first element is an error.
    with pytest.raises(ValueError) as excinfo:
        find_batch_size([[], torch.zeros(1)])
    assert str(excinfo.value) == "Cannot find the batch size from empty <class 'list'>."


def test_find_batch_size_rejects_non_tensors():
    with pytest.raises(TypeError) as excinfo:
        find_batch_size(3)
    assert str(excinfo.value) == "Can only find the batch size of tensors but got <class 'int'>."

    with pytest.raises(TypeError) as excinfo:
        find_batch_size(["a", torch.zeros(2)])
    assert str(excinfo.value) == "Can only find the batch size of tensors but got <class 'str'>."

    with pytest.raises(TypeError) as excinfo:
        find_batch_size({"k": None})
    assert str(excinfo.value) == "Can only find the batch size of tensors but got <class 'NoneType'>."


def test_find_device_returns_device_of_first_tensor_found():
    cpu = torch.device("cpu")
    assert find_device(torch.zeros(1)) == cpu
    assert find_device({"a": [1, (2, {"z": torch.zeros(1)})]}) == cpu
    assert find_device(Pair(1, torch.zeros(1))) == cpu
    assert find_device(UserDict({"a": "x", "b": [torch.zeros(1)]})) == cpu


def test_find_device_returns_none_without_tensors():
    assert find_device({}) is None
    assert find_device([]) is None
    assert find_device(()) is None
    assert find_device("x") is None
    assert find_device(None) is None
    assert find_device({"a": [1, ("b", {"c": 2.5})]}) is None


def test_concatenate_tensors_along_a_dimension():
    result = concatenate([torch.tensor([1, 2]), torch.tensor([3])])
    assert result.tolist() == [1, 2, 3]

    result = concatenate([torch.tensor([[1, 2]]), torch.tensor([[3, 4]])])
    assert result.tolist() == [[1, 2], [3, 4]]

    result = concatenate([torch.tensor([[1, 2]]), torch.tensor([[3, 4]])], dim=1)
    assert result.tolist() == [[1, 2, 3, 4]]

    # A tuple of batches works as well, and a single batch is kept.
    result = concatenate((torch.tensor([1.5]), torch.tensor([2.5])))
    assert result.tolist() == [1.5, 2.5]
    assert concatenate([torch.tensor([9, 8])]).tolist() == [9, 8]


def test_concatenate_nested_structures_keep_their_types():
    batches = [
        {"a": torch.tensor([1]), "b": [torch.tensor([2.0])]},
        {"a": torch.tensor([3]), "b": [torch.tensor([4.0])]},
        {"a": torch.tensor([5]), "b": [torch.tensor([6.0])]},
    ]
    result = concatenate(batches)
    assert isinstance(result, dict)
    assert list(result.keys()) == ["a", "b"]
    assert result["a"].tolist() == [1, 3, 5]
    assert isinstance(result["b"], list)
    assert len(result["b"]) == 1
    assert result["b"][0].tolist() == [2.0, 4.0, 6.0]

    result = concatenate([(torch.tensor([1]), torch.tensor([2])), (torch.tensor([3]), torch.tensor([4]))])
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert result[0].tolist() == [1, 3]
    assert result[1].tolist() == [2, 4]

    result = concatenate([Pair(torch.tensor([1]), torch.tensor([2])), Pair(torch.tensor([3]), torch.tensor([4]))])
    assert isinstance(result, Pair)
    assert result.a.tolist() == [1, 3]
    assert result.b.tolist() == [2, 4]

    result = concatenate([UserDict({"a": torch.tensor([1])}), UserDict({"a": torch.tensor([2])})])
    assert isinstance(result, UserDict)
    assert list(result.keys()) == ["a"]
    assert result["a"].tolist() == [1, 2]


def test_concatenate_single_non_tensor_batch_is_returned():
    assert concatenate(["abc"]) == "abc"
    assert concatenate([5]) == 5
    assert concatenate((None,)) is None


def test_concatenate_rejects_several_non_tensors():
    with pytest.raises(TypeError) as excinfo:
        concatenate([5, 6])
    assert str(excinfo.value) == "Can only concatenate tensors but got <class 'int'>"

    with pytest.raises(TypeError) as excinfo:
        concatenate(["a", "b"])
    assert str(excinfo.value) == "Can only concatenate tensors but got <class 'str'>"
