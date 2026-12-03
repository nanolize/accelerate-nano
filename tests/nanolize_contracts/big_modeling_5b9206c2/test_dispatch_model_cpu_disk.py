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
"""dispatch_model with device maps that name the processor and the disk only."""

import json
import logging
import os
from collections import OrderedDict

import pytest
import torch
import torch.nn as nn

from accelerate.big_modeling import dispatch_model
from accelerate.hooks import remove_hook_from_submodules
from accelerate.utils import offload_state_dict


MOVE_WARNING = "You shouldn't move a model that is dispatched using accelerate hooks."
MOVE_ERROR = "You can't move a model that has some modules offloaded to cpu or disk."


class ModelForTest(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(3, 4)
        self.batchnorm = nn.BatchNorm1d(4)
        self.linear2 = nn.Linear(4, 5)

    def forward(self, x):
        return self.linear2(self.batchnorm(self.linear1(x)))


def devices_of(model):
    tensors = list(model.named_parameters()) + list(model.named_buffers())
    return {name: str(tensor.device) for name, tensor in tensors}


def make_model(seed=0):
    torch.manual_seed(seed)
    return ModelForTest().eval()


X = [[0.5, -1.0, 2.0], [1.5, 0.25, -0.75]]


def test_single_cpu_map_records_the_map_and_keeps_the_model_usable(caplog):
    model = make_model()
    x = torch.tensor(X)
    expected = model(x)
    with caplog.at_level(logging.WARNING):
        returned = dispatch_model(model, {"": "cpu"})
        returned.to("cpu")
    assert returned.hf_device_map == {"": "cpu"}
    assert model.hf_device_map == {"": "cpu"}
    assert set(devices_of(returned).values()) == {"cpu"}
    assert torch.equal(returned(x), expected)
    assert MOVE_WARNING not in caplog.messages


def test_ordered_device_map_is_recorded_as_an_equal_mapping_in_the_same_order():
    model = make_model()
    device_map = OrderedDict([("linear2", "cpu"), ("batchnorm", "cpu"), ("linear1", "cpu")])
    dispatch_model(model, device_map)
    assert model.hf_device_map == {"linear1": "cpu", "batchnorm": "cpu", "linear2": "cpu"}
    assert list(model.hf_device_map) == ["linear2", "batchnorm", "linear1"]
    assert list(device_map) == ["linear2", "batchnorm", "linear1"]


def test_disk_only_map_offloads_parameters_and_writes_them_to_the_folder(tmp_path, caplog):
    model = make_model()
    x = torch.tensor(X)
    expected = model(x)
    device_map = {"linear1": "disk", "batchnorm": "disk", "linear2": "disk"}
    with caplog.at_level(logging.WARNING):
        dispatch_model(model, device_map, offload_dir=str(tmp_path))
    assert "Some parameters are on the meta device because they were offloaded to the disk." in caplog.messages
    assert model.hf_device_map == device_map
    assert devices_of(model) == {
        "linear1.weight": "meta",
        "linear1.bias": "meta",
        "batchnorm.weight": "meta",
        "batchnorm.bias": "meta",
        "linear2.weight": "meta",
        "linear2.bias": "meta",
        "batchnorm.running_mean": "cpu",
        "batchnorm.running_var": "cpu",
        "batchnorm.num_batches_tracked": "cpu",
    }
    assert sorted(os.listdir(tmp_path)) == [
        "batchnorm.bias.dat",
        "batchnorm.num_batches_tracked.dat",
        "batchnorm.running_mean.dat",
        "batchnorm.running_var.dat",
        "batchnorm.weight.dat",
        "index.json",
        "linear1.bias.dat",
        "linear1.weight.dat",
        "linear2.bias.dat",
        "linear2.weight.dat",
    ]
    with open(tmp_path / "index.json", encoding="utf-8") as f:
        index = json.load(f)
    assert index["linear1.weight"] == {"dtype": "float32", "shape": [4, 3]}
    assert index["linear2.bias"] == {"dtype": "float32", "shape": [5]}
    assert index["batchnorm.num_batches_tracked"] == {"dtype": "int64", "shape": []}
    # The forward loads the weights, and they are offloaded again after it: twice the same result.
    torch.testing.assert_close(model(x), expected, atol=1e-6, rtol=1e-6)
    assert model.linear1.weight.device == torch.device("meta")
    torch.testing.assert_close(model(x), expected, atol=1e-6, rtol=1e-6)
    assert model.linear2.weight.device == torch.device("meta")


def test_cpu_modules_stay_loaded_when_the_cpu_is_the_main_device(tmp_path):
    model = make_model()
    x = torch.tensor(X)
    expected = model(x)
    device_map = {"linear1": "cpu", "batchnorm": "disk", "linear2": "cpu"}
    dispatch_model(model, device_map, offload_dir=tmp_path)
    assert devices_of(model) == {
        "linear1.weight": "cpu",
        "linear1.bias": "cpu",
        "batchnorm.weight": "meta",
        "batchnorm.bias": "meta",
        "linear2.weight": "cpu",
        "linear2.bias": "cpu",
        "batchnorm.running_mean": "cpu",
        "batchnorm.running_var": "cpu",
        "batchnorm.num_batches_tracked": "cpu",
    }
    # Only the modules sent to the disk are written.
    assert sorted(os.listdir(tmp_path)) == [
        "batchnorm.bias.dat",
        "batchnorm.num_batches_tracked.dat",
        "batchnorm.running_mean.dat",
        "batchnorm.running_var.dat",
        "batchnorm.weight.dat",
        "index.json",
    ]
    torch.testing.assert_close(model(x), expected, atol=1e-6, rtol=1e-6)


def test_main_device_given_as_cpu_gives_the_same_placement(tmp_path):
    model = make_model()
    x = torch.tensor(X)
    expected = model(x)
    device_map = {"linear1": "disk", "batchnorm": "cpu", "linear2": "cpu"}
    dispatch_model(model, device_map, main_device="cpu", offload_dir=str(tmp_path))
    assert model.linear1.weight.device == torch.device("meta")
    assert model.batchnorm.weight.device == torch.device("cpu")
    assert model.linear2.weight.device == torch.device("cpu")
    assert model.hf_device_map == device_map
    torch.testing.assert_close(model(x), expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("offload_buffers, buffer_device", [(False, "cpu"), (True, "meta")])
def test_offload_buffers_decides_where_the_buffers_of_a_disk_module_are(tmp_path, offload_buffers, buffer_device):
    model = make_model()
    x = torch.tensor(X)
    expected = model(x)
    device_map = {"linear1": "cpu", "batchnorm": "disk", "linear2": "cpu"}
    dispatch_model(model, device_map, offload_dir=str(tmp_path), offload_buffers=offload_buffers)
    assert str(model.batchnorm.weight.device) == "meta"
    assert str(model.batchnorm.running_mean.device) == buffer_device
    assert str(model.batchnorm.running_var.device) == buffer_device
    assert str(model.batchnorm.num_batches_tracked.device) == buffer_device
    torch.testing.assert_close(model(x), expected, atol=1e-6, rtol=1e-6)
    assert str(model.batchnorm.running_mean.device) == buffer_device


def test_disk_map_without_offload_dir_names_the_modules_to_offload():
    model = make_model()
    with pytest.raises(ValueError) as excinfo:
        dispatch_model(model, {"linear1": "disk", "batchnorm": "cpu", "linear2": "disk"})
    assert str(excinfo.value) == (
        "We need an `offload_dir` to dispatch this model according to this `device_map`, the following submodules "
        "need to be offloaded: linear1, linear2."
    )
    # Nothing was dispatched: the model is as it was.
    assert set(devices_of(model).values()) == {"cpu"}
    assert not hasattr(model, "hf_device_map")


def test_incomplete_device_map_is_refused_before_anything_is_moved():
    model = make_model()
    with pytest.raises(ValueError, match="does not give any device for the following parameters"):
        dispatch_model(model, {"linear1": "cpu"})
    assert not hasattr(model, "hf_device_map")
    assert set(devices_of(model).values()) == {"cpu"}


def test_moving_a_model_with_offloaded_modules_is_refused(tmp_path, caplog):
    model = make_model()
    dispatch_model(model, {"linear1": "disk", "batchnorm": "cpu", "linear2": "cpu"}, offload_dir=str(tmp_path))
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError) as excinfo:
            model.to("cpu")
    assert str(excinfo.value) == MOVE_ERROR
    assert caplog.messages == [MOVE_WARNING]
    # A call that names no device does not warn, and is refused all the same.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError) as excinfo:
            model.to(torch.float64)
    assert str(excinfo.value) == MOVE_ERROR
    assert caplog.messages == []
    assert model.linear2.weight.dtype == torch.float32


def test_force_hooks_warns_on_a_move_until_the_hooks_are_removed(caplog):
    model = make_model()
    x = torch.tensor(X)
    expected = model(x)
    dispatch_model(model, {"": "cpu"}, force_hooks=True)
    assert model.hf_device_map == {"": "cpu"}
    assert torch.equal(model(x), expected)

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        model.to("cpu")
    assert caplog.messages == [MOVE_WARNING]
    assert [record.levelname for record in caplog.records] == ["WARNING"]
    assert [record.name for record in caplog.records] == ["accelerate.big_modeling"]

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        model.to(torch.float32)
    assert caplog.messages == []

    remove_hook_from_submodules(model)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        model.to("cpu")
    assert caplog.messages == []
    assert torch.equal(model(x), expected)


def test_weights_already_in_the_offload_folder_are_the_ones_used(tmp_path):
    source = make_model(seed=1)
    x = torch.tensor(X)
    expected = source(x)
    offload_state_dict(str(tmp_path), source.state_dict())

    other = make_model(seed=2)
    assert not torch.equal(other(x), expected)
    dispatch_model(other, {"linear1": "disk", "batchnorm": "disk", "linear2": "disk"}, offload_dir=str(tmp_path))
    torch.testing.assert_close(other(x), expected, atol=1e-6, rtol=1e-6)


def test_offload_index_is_used_with_the_folder_it_describes(tmp_path):
    source = make_model(seed=3)
    x = torch.tensor(X)
    expected = source(x)
    offload_state_dict(str(tmp_path), source.state_dict())
    with open(tmp_path / "index.json", encoding="utf-8") as f:
        index = json.load(f)

    other = make_model(seed=4)
    other.batchnorm.load_state_dict(source.batchnorm.state_dict())
    device_map = {"linear1": "disk", "batchnorm": "cpu", "linear2": "disk"}
    dispatch_model(other, device_map, offload_dir=str(tmp_path), offload_index=index)
    assert other.linear1.weight.device == torch.device("meta")
    assert other.batchnorm.weight.device == torch.device("cpu")
    assert other.hf_device_map == device_map
    torch.testing.assert_close(other(x), expected, atol=1e-6, rtol=1e-6)


def test_tied_weights_stay_tied_after_hooks_are_attached():
    torch.manual_seed(0)
    model = nn.Sequential(OrderedDict([("first", nn.Linear(4, 4)), ("second", nn.Linear(4, 4))])).eval()
    model.first.weight = model.second.weight
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    expected = model(x)
    dispatch_model(model, {"first": "cpu", "second": "cpu"}, force_hooks=True)
    assert torch.equal(model(x), expected)
    with torch.no_grad():
        model.second.weight.add_(1.0)
    # A change of one shows in the other: they are still one parameter.
    assert torch.equal(model.first.weight, model.second.weight)
    assert len(list(model.parameters())) == 3
