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

from accelerate.state import PartialState
from accelerate.utils import (
    convert_outputs_to_fp32,
    convert_to_fp32,
    gather,
    gather_object,
    pad_across_processes,
    pad_input_tensors,
    send_to_device,
)


Pair = namedtuple("Pair", "a b")


class Movable:
    def __init__(self, name):
        self.name = name

    def to(self, device, non_blocking=False):
        return f"{self.name} moved to {device} (non_blocking={non_blocking})"

    def __repr__(self):
        return f"Movable({self.name!r})"


class MovableWithoutOptions:
    def __init__(self, name):
        self.name = name

    def to(self, device):
        return f"{self.name} moved to {device}"


def plain(obj):
    """Describes a nested result with plain values only."""
    if isinstance(obj, torch.Tensor):
        return ["tensor", str(obj.dtype), list(obj.shape), obj.tolist()]
    if isinstance(obj, Mapping):
        return [type(obj).__name__, [[key, plain(value)] for key, value in obj.items()]]
    if isinstance(obj, (list, tuple)):
        return [type(obj).__name__, [plain(value) for value in obj]]
    return obj


def padded_shape(batch_size, num_processes):
    batch = torch.ones(batch_size, 2, dtype=torch.int64)
    result = pad_input_tensors(batch, batch_size, num_processes)
    return [list(result.shape), result.sum().item()]


def scenario_gather_nested_tuple_in_single_process():
    PartialState()
    return plain(gather((torch.tensor([[1, 2]]), [torch.tensor(0.5)], {"k": torch.tensor([True])})))


def scenario_gather_none_in_single_process():
    PartialState()
    return gather(None)


def scenario_gather_called_twice_on_same_tensor():
    PartialState()
    tensor = torch.tensor([3, 4])
    return [plain(gather(tensor)), plain(gather(tensor))]


def scenario_gather_object_nested_list_in_single_process():
    PartialState()
    return gather_object([[1, 2], {"k": ("a", None)}, 2.5])


def scenario_gather_object_dict_in_single_process():
    PartialState()
    return gather_object({"k": [1, 2]})


def scenario_padding_across_processes_pad_first_on_last_dim_single_process():
    PartialState()
    data = [torch.tensor([[1, 2, 3]]), {"k": torch.tensor([[0.5], [1.5]])}]
    return plain(pad_across_processes(data, dim=-1, pad_index=7, pad_first=True))


def scenario_padding_across_processes_of_empty_tensor():
    PartialState()
    return plain(pad_across_processes(torch.zeros(0, 3)))


def scenario_padding_across_processes_of_none_inside_dict():
    PartialState()
    return pad_across_processes({"k": None})


def scenario_pad_input_tensors_batch_2_processes_2():
    return padded_shape(2, 2)


def scenario_pad_input_tensors_batch_7_processes_3():
    return padded_shape(7, 3)


def scenario_pad_input_tensors_batch_9_processes_2():
    return padded_shape(9, 2)


def scenario_pad_input_tensors_batch_5_processes_4():
    return padded_shape(5, 4)


def scenario_pad_input_tensors_batch_8_processes_4():
    return padded_shape(8, 4)


def scenario_pad_input_tensors_batch_5_processes_1():
    return padded_shape(5, 1)


def scenario_pad_input_tensors_empty_batch_processes_2():
    return padded_shape(0, 2)


def scenario_pad_input_tensors_one_dimensional_floats():
    return plain(pad_input_tensors(torch.tensor([1.5, 2.5, 3.5]), 3, 2))


def scenario_pad_input_tensors_tuple_of_tensors_processes_3():
    data = (torch.tensor([[1, 2]]), [torch.tensor([[[0.5]]])])
    return plain(pad_input_tensors(data, 1, 3))


def scenario_pad_input_tensors_none_inside_list():
    return pad_input_tensors([None], 1, 2)


def scenario_fp32_conversion_of_ordered_dict_of_mixed_precisions():
    data = OrderedDict(
        [
            ("half", torch.tensor([[1.5, -0.5]], dtype=torch.float16)),
            ("bf16", torch.tensor(2.0, dtype=torch.bfloat16)),
            ("double", torch.tensor([0.25], dtype=torch.float64)),
            ("int16", torch.tensor([3], dtype=torch.int16)),
            ("bool", torch.tensor([False])),
            ("pair", Pair(torch.zeros(0, dtype=torch.float16), "text")),
        ]
    )
    return plain(convert_to_fp32(data))


def scenario_convert_outputs_to_fp32_function_returning_tuple():
    def model_forward(x, y=None):
        return x, [y, "aux"], 1

    forward = convert_outputs_to_fp32(model_forward)
    half = torch.tensor([1.5], dtype=torch.float16)
    return plain(forward(half, y=torch.tensor([2], dtype=torch.int8)))


def scenario_convert_outputs_to_fp32_names_of_returned_functions():
    def model_forward(x):
        return x

    forward = convert_outputs_to_fp32(model_forward)
    return [forward.__name__, forward.__wrapped__.__name__]


def scenario_convert_outputs_to_fp32_function_that_raises():
    def model_forward(x):
        raise KeyError("missing input")

    return convert_outputs_to_fp32(model_forward)(1)


def scenario_sending_objects_with_to_inside_nested_structure():
    data = OrderedDict(
        [
            ("a", [Movable("first"), (MovableWithoutOptions("second"), 5)]),
            ("b", Pair(Movable("third"), "s")),
        ]
    )
    return plain(send_to_device(data, "cpu", non_blocking=True))


def scenario_sending_object_with_to_to_npu_string():
    return send_to_device(Movable("module"), "npu")


def scenario_sending_with_skip_keys_in_nested_user_dict():
    data = UserDict(
        {"keep": Movable("kept"), "inner": {"keep": Movable("inner kept"), "move": Movable("inner moved")}}
    )
    return plain(send_to_device(data, "cpu", skip_keys="keep"))


def scenario_sending_with_skip_keys_given_list_data():
    return plain(send_to_device([Movable("in list"), {"skip": Movable("skipped")}], "cpu", skip_keys=["skip", 0]))


def scenario_sending_tensors_to_cpu_keeps_dtype_and_values():
    data = {"x": torch.tensor([[1, 2]], dtype=torch.int8), "y": (torch.tensor(0.5, dtype=torch.float64), None)}
    result = send_to_device(data, torch.device("cpu"))
    return [plain(result), str(result["x"].device), str(result["y"][0].device)]
