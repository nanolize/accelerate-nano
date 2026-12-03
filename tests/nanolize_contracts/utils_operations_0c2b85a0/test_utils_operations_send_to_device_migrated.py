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
from collections import UserDict, namedtuple

import torch

from accelerate.state import PartialState
from accelerate.utils import send_to_device


ExampleNamedTuple = namedtuple("ExampleNamedTuple", "a b c")


def test_send_to_device():
    # logging requires initialized state
    PartialState()

    tensor = torch.randn(5, 2)
    device = torch.device("cpu:0")

    result1 = send_to_device(tensor, device)
    assert torch.equal(result1.cpu(), tensor)

    result2 = send_to_device((tensor, [tensor, tensor], 1), device)
    assert isinstance(result2, tuple)
    assert torch.equal(result2[0].cpu(), tensor)
    assert isinstance(result2[1], list)
    assert torch.equal(result2[1][0].cpu(), tensor)
    assert torch.equal(result2[1][1].cpu(), tensor)
    assert result2[2] == 1

    result2 = send_to_device({"a": tensor, "b": [tensor, tensor], "c": 1}, device)
    assert isinstance(result2, dict)
    assert torch.equal(result2["a"].cpu(), tensor)
    assert isinstance(result2["b"], list)
    assert torch.equal(result2["b"][0].cpu(), tensor)
    assert torch.equal(result2["b"][1].cpu(), tensor)
    assert result2["c"] == 1

    result3 = send_to_device(ExampleNamedTuple(a=tensor, b=[tensor, tensor], c=1), device)
    assert isinstance(result3, ExampleNamedTuple)
    assert torch.equal(result3.a.cpu(), tensor)
    assert isinstance(result3.b, list)
    assert torch.equal(result3.b[0].cpu(), tensor)
    assert torch.equal(result3.b[1].cpu(), tensor)
    assert result3.c == 1

    result4 = send_to_device(UserDict({"a": tensor, "b": [tensor, tensor], "c": 1}), device)
    assert isinstance(result4, UserDict)
    assert torch.equal(result4["a"].cpu(), tensor)
    assert isinstance(result4["b"], list)
    assert torch.equal(result4["b"][0].cpu(), tensor)
    assert torch.equal(result4["b"][1].cpu(), tensor)
    assert result4["c"] == 1
