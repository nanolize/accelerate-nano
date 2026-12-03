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
"""load_checkpoint_and_dispatch with checkpoints of a tiny model, on the processor and the disk."""

import os

import pytest
import torch
import torch.nn as nn

import accelerate
from accelerate.big_modeling import init_empty_weights, load_checkpoint_and_dispatch


DEVICE_MAP_ERROR = (
    "If passing a string for `device_map`, please choose 'auto', 'balanced', 'balanced_low_0' or 'sequential'."
)


class ModelForTest(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(3, 4)
        self.batchnorm = nn.BatchNorm1d(4)
        self.linear2 = nn.Linear(4, 5)

    def forward(self, x):
        return self.linear2(self.batchnorm(self.linear1(x)))


X = [[0.5, -1.0, 2.0], [1.5, 0.25, -0.75]]


def save_source(tmp_path, seed=0):
    torch.manual_seed(seed)
    source = ModelForTest().eval()
    checkpoint = os.path.join(str(tmp_path), "pt_model.bin")
    torch.save(source.state_dict(), checkpoint)
    return source, checkpoint


def fresh_model(seed=100):
    torch.manual_seed(seed)
    return ModelForTest().eval()


@pytest.mark.parametrize("device_map", ["cpu", "disk", "Auto", ""])
def test_unknown_device_map_string_is_refused(tmp_path, device_map):
    source, checkpoint = save_source(tmp_path)
    model = fresh_model()
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    with pytest.raises(ValueError) as excinfo:
        load_checkpoint_and_dispatch(model, checkpoint, device_map=device_map)
    assert str(excinfo.value) == DEVICE_MAP_ERROR
    # The refusal comes before the checkpoint is read into the model.
    assert all(torch.equal(before[name], tensor) for name, tensor in model.state_dict().items())
    assert len(before) == 9


def test_without_device_map_the_weights_are_loaded_and_nothing_is_dispatched(tmp_path):
    source, checkpoint = save_source(tmp_path)
    x = torch.tensor(X)
    model = fresh_model()
    assert not torch.equal(model(x), source(x))
    loaded = load_checkpoint_and_dispatch(model, checkpoint)
    assert not hasattr(loaded, "hf_device_map")
    state_dict = loaded.state_dict()
    expected = source.state_dict()
    assert list(state_dict) == list(expected)
    for name in expected:
        assert torch.equal(state_dict[name], expected[name]), name
    assert torch.equal(loaded(x), source(x))


def test_empty_model_gets_real_weights_on_the_cpu(tmp_path):
    source, checkpoint = save_source(tmp_path)
    x = torch.tensor(X)
    with init_empty_weights():
        model = ModelForTest()
    model.eval()
    assert model.linear1.weight.device == torch.device("meta")
    loaded = load_checkpoint_and_dispatch(model, checkpoint, device_map={"": "cpu"})
    assert loaded.hf_device_map == {"": "cpu"}
    assert {str(param.device) for param in loaded.parameters()} == {"cpu"}
    assert torch.equal(loaded.linear1.weight, source.linear1.weight)
    assert torch.equal(loaded(x), source(x))


@pytest.mark.parametrize("device_map", ["auto", "balanced", "balanced_low_0", "sequential"])
def test_named_strategies_place_everything_on_the_only_device_allowed(tmp_path, device_map):
    source, checkpoint = save_source(tmp_path)
    x = torch.tensor(X)
    loaded = load_checkpoint_and_dispatch(fresh_model(), checkpoint, device_map=device_map, max_memory={"cpu": "1GB"})
    assert loaded.hf_device_map == {"": "cpu"}
    assert {str(param.device) for param in loaded.parameters()} == {"cpu"}
    assert torch.equal(loaded(x), source(x))


def test_sequential_strategy_without_room_sends_the_model_to_the_disk(tmp_path):
    source, checkpoint = save_source(tmp_path)
    x = torch.tensor(X)
    offload_folder = tmp_path / "offload"
    loaded = load_checkpoint_and_dispatch(
        fresh_model(), checkpoint, device_map="sequential", max_memory={"cpu": 40}, offload_folder=str(offload_folder)
    )
    assert loaded.hf_device_map == {"": "disk"}
    assert {str(param.device) for param in loaded.parameters()} == {"meta"}
    assert sorted(os.listdir(offload_folder)) == [
        "batchnorm.bias.dat",
        "batchnorm.weight.dat",
        "index.json",
        "linear1.bias.dat",
        "linear1.weight.dat",
        "linear2.bias.dat",
        "linear2.weight.dat",
    ]
    torch.testing.assert_close(loaded(x), source(x), atol=1e-6, rtol=1e-6)


def test_disk_modules_are_offloaded_to_the_folder_and_the_rest_is_loaded(tmp_path):
    source, checkpoint = save_source(tmp_path)
    x = torch.tensor(X)
    offload_folder = tmp_path / "offload"
    device_map = {"linear1": "disk", "batchnorm": "cpu", "linear2": "cpu"}
    loaded = load_checkpoint_and_dispatch(
        fresh_model(), checkpoint, device_map=device_map, offload_folder=str(offload_folder)
    )
    assert loaded.hf_device_map == device_map
    assert loaded.linear1.weight.device == torch.device("meta")
    assert loaded.linear1.bias.device == torch.device("meta")
    assert loaded.batchnorm.weight.device == torch.device("cpu")
    assert torch.equal(loaded.linear2.weight, source.linear2.weight)
    assert sorted(os.listdir(offload_folder)) == ["index.json", "linear1.bias.dat", "linear1.weight.dat"]
    torch.testing.assert_close(loaded(x), source(x), atol=1e-6, rtol=1e-6)
    assert loaded.linear1.weight.device == torch.device("meta")


def test_disk_modules_without_offload_folder_are_refused(tmp_path):
    source, checkpoint = save_source(tmp_path)
    device_map = {"linear1": "disk", "batchnorm": "cpu", "linear2": "cpu"}
    with pytest.raises(ValueError, match="offload_folder"):
        load_checkpoint_and_dispatch(fresh_model(), checkpoint, device_map=device_map)


@pytest.mark.parametrize("dtype", [torch.float16, "float16"])
def test_dtype_converts_the_floating_point_weights_that_are_loaded(tmp_path, dtype):
    source, checkpoint = save_source(tmp_path)
    loaded = load_checkpoint_and_dispatch(fresh_model(), checkpoint, device_map={"": "cpu"}, dtype=dtype)
    assert {name: str(tensor.dtype) for name, tensor in loaded.state_dict().items()} == {
        "linear1.weight": "torch.float16",
        "linear1.bias": "torch.float16",
        "batchnorm.weight": "torch.float16",
        "batchnorm.bias": "torch.float16",
        "batchnorm.running_mean": "torch.float16",
        "batchnorm.running_var": "torch.float16",
        "batchnorm.num_batches_tracked": "torch.int64",
        "linear2.weight": "torch.float16",
        "linear2.bias": "torch.float16",
    }
    assert torch.equal(loaded.linear1.weight, source.linear1.weight.to(torch.float16))


def test_strict_decides_whether_a_checkpoint_with_other_keys_is_accepted(tmp_path):
    source, checkpoint = save_source(tmp_path)
    state_dict = source.state_dict()
    del state_dict["linear2.bias"]
    state_dict["extra"] = torch.zeros(1)
    partial = os.path.join(str(tmp_path), "partial.bin")
    torch.save(state_dict, partial)

    model = fresh_model()
    bias_before = model.linear2.bias.clone()
    loaded = load_checkpoint_and_dispatch(model, partial, device_map={"": "cpu"}, strict=False)
    assert torch.equal(loaded.linear1.weight, source.linear1.weight)
    assert torch.equal(loaded.linear2.bias, bias_before)
    assert "extra" not in loaded.state_dict()

    with pytest.raises(ValueError, match="extra"):
        load_checkpoint_and_dispatch(fresh_model(), partial, device_map={"": "cpu"}, strict=True)


def test_missing_checkpoint_is_refused(tmp_path):
    missing = os.path.join(str(tmp_path), "missing.bin")
    with pytest.raises(ValueError, match="`checkpoint` should be the path to a file"):
        load_checkpoint_and_dispatch(fresh_model(), missing, device_map={"": "cpu"})


def test_top_level_name_and_force_hooks(tmp_path):
    source, checkpoint = save_source(tmp_path)
    x = torch.tensor(X)
    device_map = {"linear1": "cpu", "batchnorm": "cpu", "linear2": "cpu"}
    model = fresh_model()
    loaded = accelerate.load_checkpoint_and_dispatch(model, checkpoint, device_map=device_map, force_hooks=True)
    assert loaded.hf_device_map == {"linear1": "cpu", "batchnorm": "cpu", "linear2": "cpu"}
    assert torch.equal(loaded.linear2.bias, source.linear2.bias)
    assert torch.equal(loaded(x), source(x))
