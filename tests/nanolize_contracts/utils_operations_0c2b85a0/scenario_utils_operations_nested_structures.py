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
from collections.abc import Mapping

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


class Triple(Pair):
    pass


def plain(obj):
    """Describes a nested result with plain values only."""
    if isinstance(obj, torch.Tensor):
        return ["tensor", str(obj.dtype), list(obj.shape), obj.tolist()]
    if isinstance(obj, Mapping):
        return [type(obj).__name__, [[key, plain(value)] for key, value in obj.items()]]
    if isinstance(obj, (list, tuple)):
        return [type(obj).__name__, [plain(value) for value in obj]]
    return obj


def is_str(obj):
    return isinstance(obj, str)


def shout(text, suffix, times=1):
    return (text.upper() + suffix) * times


def scenario_is_namedtuple_on_subclass_of_a_namedtuple():
    return is_namedtuple(Triple(1, 2))


def scenario_is_namedtuple_on_list_of_namedtuples():
    return is_namedtuple([Pair(1, 2)])


def scenario_honor_type_on_namedtuple_subclass():
    return plain(honor_type(Triple(1, 2), (x + 1 for x in (10, 20))))


def scenario_honor_type_list_from_string_generator():
    return honor_type(["x"], (c for c in "abc"))


def scenario_recursively_apply_strings_with_args_and_kwargs():
    data = OrderedDict([("k", ["ab", ("cd", 1)]), ("m", Pair("ef", None))])
    return plain(recursively_apply(shout, data, "!", test_type=is_str, times=2))


def scenario_recursively_apply_default_test_type_leaves_numbers():
    return plain(recursively_apply(torch.neg, [1, 2.5, torch.tensor([1, -2]), {"k": torch.tensor(3.0)}]))


def scenario_recursively_apply_error_for_number_inside_tuple():
    return recursively_apply(shout, {"k": ("ab", 3)}, "!", test_type=is_str, error_on_other_type=True)


def scenario_recursively_apply_error_for_tensor_with_string_test_type():
    return recursively_apply(shout, [torch.tensor([1])], "!", test_type=is_str, error_on_other_type=True)


def scenario_listify_mixed_dtypes_in_user_dict():
    data = UserDict(
        {
            "int8": torch.tensor([[1, -2]], dtype=torch.int8),
            "double": torch.tensor([0.5, 0.125], dtype=torch.float64),
            "half": torch.tensor([1.5], dtype=torch.float16),
            "empty": torch.zeros(2, 0),
            "other": ["text", None, 3],
        }
    )
    return plain(listify(data))


def scenario_listify_scalar_bfloat16_tensor():
    return listify(torch.tensor(2.5, dtype=torch.bfloat16))


def scenario_find_batch_size_first_key_of_nested_mapping():
    data = OrderedDict([("first", {"inner": [torch.zeros(9, 1)]}), ("second", torch.zeros(2))])
    return find_batch_size(data)


def scenario_find_batch_size_empty_user_dict():
    return find_batch_size(UserDict())


def scenario_find_batch_size_first_element_is_a_string():
    return find_batch_size(("text", torch.zeros(2)))


def scenario_find_batch_size_first_element_is_a_float():
    return find_batch_size({"x": [1.5]})


def scenario_find_device_tensor_deep_in_nested_tuples():
    return str(find_device(("a", [None, ({"k": (torch.zeros(2, dtype=torch.int8),)},)])))


def scenario_find_device_on_number():
    return find_device(1.5)


def scenario_concatenate_single_dict_batch():
    return plain(concatenate([{"a": torch.tensor([1, 2]), "b": (torch.tensor([[0.5]]),)}]))


def scenario_concatenate_negative_dim():
    return plain(concatenate([torch.tensor([[1], [2]]), torch.tensor([[3], [4]])], dim=-1))


def scenario_concatenate_nested_lists_along_dim_1():
    batches = [
        [torch.tensor([[1, 2]]), {"k": torch.tensor([[0.5]])}],
        [torch.tensor([[3]]), {"k": torch.tensor([[1.5]])}],
    ]
    return plain(concatenate(batches, dim=1))


def scenario_concatenate_dicts_with_different_keys():
    return concatenate([{"a": torch.tensor([1])}, {"b": torch.tensor([2])}])


def scenario_concatenate_two_none_batches():
    return concatenate([None, None])


def scenario_concatenate_single_number_in_tuple():
    return concatenate((2.5,))
