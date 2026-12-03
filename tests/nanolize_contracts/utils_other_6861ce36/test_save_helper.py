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
import io
import logging
from collections import OrderedDict

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn

from accelerate.utils import save


class SharedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(3, 3)
        self.b = self.a


def test_save_writes_what_torch_load_reads_back(tmp_path):
    path = tmp_path / "obj.bin"
    assert save({"weight": torch.arange(6.0).reshape(2, 3), "step": 5, "names": ["a", "b"]}, path) is None
    loaded = torch.load(path, weights_only=True)
    assert sorted(loaded) == ["names", "step", "weight"]
    assert torch.equal(loaded["weight"], torch.arange(6.0).reshape(2, 3))
    assert loaded["step"] == 5
    assert loaded["names"] == ["a", "b"]


def test_save_on_each_node_also_writes_in_a_single_process(tmp_path):
    path = tmp_path / "node.bin"
    save([1, "a", 2.5], path, save_on_each_node=True)
    assert torch.load(path, weights_only=True) == [1, "a", 2.5]


def test_save_takes_a_file_like_object():
    buffer = io.BytesIO()
    save({"a": torch.tensor([0, 1, 2])}, buffer)
    assert buffer.tell() > 0
    buffer.seek(0)
    loaded = torch.load(buffer, weights_only=True)
    assert list(loaded) == ["a"]
    assert loaded["a"].tolist() == [0, 1, 2]


def test_save_safe_serialization_writes_safetensors_with_the_pt_format(tmp_path):
    path = tmp_path / "model.safetensors"
    model = nn.Linear(3, 2)
    state_dict = model.state_dict()
    save(state_dict, str(path), safe_serialization=True)
    loaded = load_file(str(path))
    assert sorted(loaded) == ["bias", "weight"]
    assert torch.equal(loaded["weight"], model.weight)
    assert torch.equal(loaded["bias"], model.bias)
    with safe_open(str(path), framework="pt") as handle:
        assert handle.metadata() == {"format": "pt"}


def test_save_safe_serialization_drops_shared_tensors_with_one_warning(tmp_path, caplog):
    path = tmp_path / "shared.safetensors"
    model = SharedModel()
    state_dict = model.state_dict()
    assert list(state_dict) == ["a.weight", "a.bias", "b.weight", "b.bias"]
    with caplog.at_level(logging.WARNING):
        save(state_dict, str(path), safe_serialization=True)
    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 1
    assert caplog.records[0].levelname == "WARNING"
    assert "Removed shared tensor" in messages[0]
    assert "'b.weight'" in messages[0]
    assert "'b.bias'" in messages[0]
    assert "'a.weight'" not in messages[0]
    assert messages[0].endswith(
        "while saving. This should be OK, but check by verifying that you don't receive any warning while reloading"
    )
    loaded = load_file(str(path))
    assert sorted(loaded) == ["a.bias", "a.weight"]
    assert torch.equal(loaded["a.weight"], model.a.weight)


def test_save_safe_serialization_without_shared_tensors_does_not_warn(tmp_path, caplog):
    path = tmp_path / "plain.safetensors"
    with caplog.at_level(logging.WARNING):
        save(nn.Linear(2, 2).state_dict(), str(path), safe_serialization=True)
    assert [record.getMessage() for record in caplog.records if "shared tensor" in record.getMessage()] == []
    assert sorted(load_file(str(path))) == ["bias", "weight"]


def test_save_safe_serialization_stores_a_non_contiguous_tensor(tmp_path):
    path = tmp_path / "view.safetensors"
    tensor = torch.arange(6.0).reshape(2, 3).t()
    assert not tensor.is_contiguous()
    save(OrderedDict(x=tensor), str(path), safe_serialization=True)
    loaded = load_file(str(path))
    assert list(loaded) == ["x"]
    assert loaded["x"].tolist() == [[0.0, 3.0], [1.0, 4.0], [2.0, 5.0]]


def test_save_safe_serialization_rejects_what_is_no_dict_of_tensors(tmp_path):
    path = tmp_path / "bad.safetensors"
    with pytest.raises(ValueError):
        save([1, 2], str(path), safe_serialization=True)
    assert not path.exists()
