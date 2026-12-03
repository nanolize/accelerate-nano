"""Tensor placement, offloaded modules, checkpoint loading and device maps on the processor."""

import json
import os

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

import accelerate
import accelerate.utils
from accelerate.big_modeling import cpu_offload
from accelerate.hooks import remove_hook_from_submodules
from accelerate.utils import has_offloaded_params
from accelerate.utils.modeling import (
    align_module_device,
    get_balanced_memory,
    get_state_dict_from_offload,
    get_state_dict_offloaded_model,
    infer_auto_device_map,
    load_checkpoint_in_model,
    load_state_dict,
    set_module_tensor_to_device,
)


CPU = torch.device("cpu")
META = torch.device("meta")


class ModelForTest(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(3, 4)
        self.batchnorm = nn.BatchNorm1d(4)
        self.linear2 = nn.Linear(4, 5)

    def forward(self, x):
        return self.linear2(self.batchnorm(self.linear1(x)))


class Nested(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = ModelForTest()


def make_models():
    torch.manual_seed(0)
    source = ModelForTest()
    torch.manual_seed(1)
    target = ModelForTest()
    return source, target


def cloned_state(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def assert_same_state(model, expected):
    state = model.state_dict()
    assert sorted(state) == sorted(expected)
    for key in expected:
        assert torch.equal(state[key], expected[key]), key


# set_module_tensor_to_device


def test_set_module_tensor_value_takes_the_dtype_of_the_module():
    model = ModelForTest()
    value = torch.arange(12, dtype=torch.float64).reshape(4, 3)
    assert set_module_tensor_to_device(model, "linear1.weight", "cpu", value=value) is None
    assert isinstance(model.linear1.weight, nn.Parameter)
    assert model.linear1.weight.dtype == torch.float32
    assert model.linear1.weight.requires_grad is True
    assert torch.equal(model.linear1.weight, value.to(torch.float32))
    assert model.linear1.weight.device == CPU


def test_set_module_tensor_dtype_casts_floats_and_keeps_integers():
    model = ModelForTest()
    value = torch.ones(4, 3)
    set_module_tensor_to_device(model, "linear1.weight", "cpu", value=value, dtype=torch.float16)
    assert model.linear1.weight.dtype == torch.float16
    assert torch.equal(model.linear1.weight, torch.ones(4, 3, dtype=torch.float16))
    set_module_tensor_to_device(
        model, "batchnorm.num_batches_tracked", "cpu", value=torch.tensor(7), dtype=torch.float16
    )
    assert model.batchnorm.num_batches_tracked.dtype == torch.int64
    assert model.batchnorm.num_batches_tracked.item() == 7


def test_set_module_tensor_buffer_and_nested_name():
    model = Nested()
    set_module_tensor_to_device(model, "model.batchnorm.running_mean", "cpu", value=torch.full((4,), 2.5))
    assert torch.equal(model.model.batchnorm.running_mean, torch.full((4,), 2.5))
    assert not isinstance(model.model.batchnorm.running_mean, nn.Parameter)
    assert "model.batchnorm.running_mean" in dict(model.named_buffers())


def test_set_module_tensor_keeps_requires_grad_false():
    model = ModelForTest()
    model.linear1.weight.requires_grad_(False)
    set_module_tensor_to_device(model, "linear1.weight", "cpu", value=torch.zeros(4, 3))
    assert model.linear1.weight.requires_grad is False
    assert isinstance(model.linear1.weight, nn.Parameter)
    set_module_tensor_to_device(model, "linear1.weight", "meta")
    assert model.linear1.weight.requires_grad is False
    assert model.linear1.weight.device == META


def test_set_module_tensor_meta_round_trip_needs_a_value():
    model = ModelForTest()
    set_module_tensor_to_device(model, "linear1.weight", "meta")
    assert model.linear1.weight.device == META
    assert model.linear1.weight.shape == (4, 3)
    assert model.linear1.bias.device == CPU
    with pytest.raises(ValueError) as error:
        set_module_tensor_to_device(model, "linear1.weight", "cpu")
    assert str(error.value) == "weight is on the meta device, we need a `value` to put in on cpu."
    # Meta to meta needs none.
    set_module_tensor_to_device(model, "linear1.weight", torch.device("meta"))
    assert model.linear1.weight.device == META
    set_module_tensor_to_device(model, "linear1.weight", "cpu", value=torch.ones(4, 3))
    assert model.linear1.weight.device == CPU
    assert torch.equal(model.linear1.weight, torch.ones(4, 3))


def test_set_module_tensor_meta_with_dtype():
    model = ModelForTest()
    set_module_tensor_to_device(model, "linear1.weight", "meta", dtype=torch.float16)
    assert model.linear1.weight.device == META
    assert model.linear1.weight.dtype == torch.float16
    set_module_tensor_to_device(model, "batchnorm.num_batches_tracked", "meta", dtype=torch.float16)
    assert model.batchnorm.num_batches_tracked.device == META
    assert model.batchnorm.num_batches_tracked.dtype == torch.int64


def test_set_module_tensor_rejects_unknown_name_and_wrong_shape():
    model = ModelForTest()
    with pytest.raises(ValueError) as error:
        set_module_tensor_to_device(model.linear1, "nothing", "cpu")
    assert str(error.value) == f"{model.linear1} does not have a parameter or a buffer named nothing."
    with pytest.raises(ValueError) as error:
        set_module_tensor_to_device(model, "linear1.weight", "cpu", value=torch.zeros(3, 4))
    assert str(error.value) == (
        'Trying to set a tensor of shape torch.Size([3, 4]) in "weight" (which has shape torch.Size([4, 3])), '
        "this looks incorrect."
    )
    # The module is as it was after the refusal.
    assert model.linear1.weight.shape == (4, 3)


def test_set_module_tensor_reuses_tied_tensor_from_map():
    first = nn.Linear(3, 4)
    second = nn.Linear(3, 4)
    value = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    original = value.clone()
    tied_params_map = {value.data_ptr(): {}}
    set_module_tensor_to_device(first, "weight", "cpu", value=value, tied_params_map=tied_params_map)
    assert list(tied_params_map) == [value.data_ptr()]
    assert list(tied_params_map[value.data_ptr()]) == ["cpu"]
    assert torch.equal(tied_params_map[value.data_ptr()]["cpu"], original)
    set_module_tensor_to_device(second, "weight", "cpu", value=value, tied_params_map=tied_params_map)
    assert torch.equal(second.weight, original)
    # Both modules now share one tensor: a change of one shows in the other.
    with torch.no_grad():
        first.weight.add_(1.0)
    assert torch.equal(first.weight, original + 1.0)
    assert torch.equal(second.weight, original + 1.0)


# has_offloaded_params, align_module_device


def test_has_offloaded_params_follows_the_hooks():
    model = ModelForTest()
    assert has_offloaded_params(model) is False
    assert has_offloaded_params(model.linear1) is False
    cpu_offload(model, execution_device="cpu")
    assert has_offloaded_params(model.linear1) is True
    assert has_offloaded_params(model.batchnorm) is True
    assert has_offloaded_params(model.linear2) is True
    remove_hook_from_submodules(model)
    assert has_offloaded_params(model.linear1) is False
    assert has_offloaded_params(model.batchnorm) is False


def test_align_module_device_without_hook_restores_after_error():
    model = ModelForTest()
    before = cloned_state(model)
    with pytest.raises(RuntimeError, match="inside"):
        with align_module_device(model.linear1, execution_device="cpu"):
            assert model.linear1.weight.device == CPU
            assert torch.equal(model.linear1.weight, before["linear1.weight"])
            raise RuntimeError("inside")
    assert model.linear1.weight.device == CPU
    assert isinstance(model.linear1.weight, nn.Parameter)
    assert_same_state(model, before)


def test_align_module_device_onloads_offloaded_module_only_inside():
    model = ModelForTest()
    before = cloned_state(model)
    cpu_offload(model, execution_device="cpu")
    assert model.linear1.weight.device == META
    assert model.batchnorm.weight.device == META

    for execution_device in (None, "cpu", torch.device("cpu")):
        with align_module_device(model.batchnorm, execution_device):
            assert model.batchnorm.weight.device == CPU
            assert model.batchnorm.bias.device == CPU
            assert torch.equal(model.batchnorm.weight, before["batchnorm.weight"])
            assert torch.equal(model.batchnorm.bias, before["batchnorm.bias"])
            assert model.linear1.weight.device == META
            assert model.linear2.weight.device == META
        assert model.batchnorm.weight.device == META
        assert model.batchnorm.bias.device == META
        assert model.linear1.weight.device == META


def test_align_module_device_offloads_again_after_error():
    model = ModelForTest()
    before = cloned_state(model)
    cpu_offload(model, execution_device="cpu")
    with pytest.raises(KeyError):
        with align_module_device(model.linear2, "cpu"):
            assert model.linear2.weight.device == CPU
            raise KeyError("inside")
    assert model.linear2.weight.device == META
    # The module can be aligned again afterwards and still gives its weights.
    with align_module_device(model.linear2):
        assert torch.equal(model.linear2.weight, before["linear2.weight"])
        assert torch.equal(model.linear2.bias, before["linear2.bias"])
    assert model.linear2.bias.device == META


# state dicts of offloaded models


def test_get_state_dict_offloaded_model_gives_all_weights_on_cpu():
    model = ModelForTest()
    before = cloned_state(model)
    cpu_offload(model, execution_device="cpu")
    state_dict = get_state_dict_offloaded_model(model)
    assert sorted(state_dict) == sorted(before)
    for key, value in before.items():
        assert state_dict[key].device == CPU
        assert torch.equal(state_dict[key], value), key
    # The model is still offloaded afterwards.
    assert model.linear1.weight.device == META
    assert model.linear2.bias.device == META


def test_get_state_dict_offloaded_model_of_plain_and_nested_model():
    model = Nested()
    before = cloned_state(model)
    state_dict = get_state_dict_offloaded_model(model)
    # Only tensors of leaf modules below the root are named, each under its full name.
    assert sorted(state_dict) == sorted(before)
    for key, value in before.items():
        assert torch.equal(state_dict[key], value), key
    assert get_state_dict_offloaded_model(nn.ReLU()) == {}


def test_get_state_dict_from_offload_fills_only_named_keys():
    model = ModelForTest()
    before = cloned_state(model)
    cpu_offload(model, execution_device="cpu")
    state_dict = {"linear2.weight": "", "linear1.weight": "untouched"}
    result = get_state_dict_from_offload(model.linear2, "linear2.weight", state_dict, device_to_put_offload="cpu")
    assert sorted(result) == ["linear1.weight", "linear2.weight"]
    assert result["linear1.weight"] == "untouched"
    assert result["linear2.weight"].device == CPU
    assert torch.equal(result["linear2.weight"], before["linear2.weight"])
    assert model.linear2.weight.device == META

    both = get_state_dict_from_offload(model.linear2, "linear2.bias", {"linear2.weight": "", "linear2.bias": ""})
    assert torch.equal(both["linear2.weight"], before["linear2.weight"])
    assert torch.equal(both["linear2.bias"], before["linear2.bias"])


def test_get_state_dict_from_offload_of_module_that_is_not_offloaded():
    model = ModelForTest()
    before = cloned_state(model)
    result = get_state_dict_from_offload(model.linear1, "linear1.weight", {"linear1.weight": ""})
    assert list(result) == ["linear1.weight"]
    assert torch.equal(result["linear1.weight"], before["linear1.weight"])
    assert get_state_dict_from_offload(model.linear1, "linear1.weight", {}) == {}


# load_state_dict


def test_load_state_dict_safetensors_device_maps(tmp_path):
    source, _ = make_models()
    expected = cloned_state(source)
    path = str(tmp_path / "model.safetensors")
    save_file(source.state_dict(), path, metadata={"format": "pt"})
    for device_map in (
        None,
        {"": "cpu"},
        {"": "disk"},
        {"linear1": "cpu", "batchnorm": "disk", "linear2": "cpu"},
        {"linear1": "cpu"},
    ):
        loaded = load_state_dict(path, device_map=device_map)
        assert sorted(loaded) == sorted(expected), device_map
        for key, value in expected.items():
            assert loaded[key].device == CPU
            assert torch.equal(loaded[key], value)


def test_load_state_dict_torch_file_and_missing_metadata(tmp_path):
    source, _ = make_models()
    expected = cloned_state(source)
    bin_path = str(tmp_path / "model.bin")
    torch.save(source.state_dict(), bin_path)
    loaded = load_state_dict(bin_path)
    assert sorted(loaded) == sorted(expected)
    assert all(torch.equal(loaded[k], expected[k]) for k in expected)

    bare = str(tmp_path / "bare.safetensors")
    save_file(source.state_dict(), bare)
    loaded = load_state_dict(bare)
    assert sorted(loaded) == sorted(expected)
    assert all(torch.equal(loaded[k], expected[k]) for k in expected)


def test_load_state_dict_rejects_other_formats(tmp_path):
    tensors = {"w": torch.zeros(2)}
    tf_path = str(tmp_path / "tf.safetensors")
    save_file(tensors, tf_path, metadata={"format": "tf"})
    with pytest.raises(ValueError) as error:
        load_state_dict(tf_path)
    assert str(error.value) == "The checkpoint passed was saved with tf, we need a the pt format."

    flax_path = str(tmp_path / "flax.safetensors")
    save_file(tensors, flax_path, metadata={"format": "flax"})
    with pytest.raises(ValueError) as error:
        load_state_dict(flax_path, device_map={"": "cpu"})
    assert str(error.value) == "The checkpoint passed was saved with flax, we need a the pt format."

    odd_path = str(tmp_path / "odd.safetensors")
    save_file(tensors, odd_path, metadata={"format": "np"})
    with pytest.raises(OSError) as error:
        load_state_dict(odd_path)
    assert str(error.value) == (
        f"The safetensors archive passed at {odd_path} does not contain the valid metadata. Make sure "
        "you save your model with the `save_pretrained` method."
    )


# load_checkpoint_in_model


@pytest.mark.parametrize("device_map", [None, {"": "cpu"}, {"linear1": "cpu", "batchnorm": "cpu", "linear2": "cpu"}])
@pytest.mark.parametrize("layout", ["safetensors_file", "bin_file", "safetensors_folder", "bin_folder"])
def test_load_checkpoint_in_model_layouts(tmp_path, layout, device_map):
    source, target = make_models()
    expected = cloned_state(source)
    if layout == "safetensors_file":
        checkpoint = tmp_path / "weights.safetensors"
        save_file(source.state_dict(), str(checkpoint), metadata={"format": "pt"})
    elif layout == "bin_file":
        checkpoint = tmp_path / "weights.bin"
        torch.save(source.state_dict(), str(checkpoint))
    elif layout == "safetensors_folder":
        checkpoint = tmp_path
        save_file(source.state_dict(), str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    else:
        checkpoint = tmp_path
        torch.save(source.state_dict(), str(tmp_path / "pytorch_model.bin"))
    assert not torch.equal(target.linear1.weight, expected["linear1.weight"])
    assert load_checkpoint_in_model(target, str(checkpoint), device_map=device_map) is None
    assert_same_state(target, expected)
    assert isinstance(target.linear1.weight, nn.Parameter)
    assert target.linear1.weight.device == CPU


@pytest.mark.parametrize("wrapped", [True, False])
@pytest.mark.parametrize("by_folder", [True, False])
@pytest.mark.parametrize("device_map", [None, {"": "cpu"}])
def test_load_checkpoint_in_model_sharded(tmp_path, wrapped, by_folder, device_map):
    source, target = make_models()
    expected = cloned_state(source)
    state = source.state_dict()
    first = {k: v for k, v in state.items() if k.startswith("linear1")}
    second = {k: v for k, v in state.items() if not k.startswith("linear1")}
    save_file(first, str(tmp_path / "first.safetensors"), metadata={"format": "pt"})
    save_file(second, str(tmp_path / "second.safetensors"), metadata={"format": "pt"})
    weight_map = {k: "first.safetensors" for k in first}
    weight_map.update({k: "second.safetensors" for k in second})
    index = {"metadata": {}, "weight_map": weight_map} if wrapped else weight_map
    index_path = tmp_path / "weights.index.json"
    index_path.write_text(json.dumps(index), encoding="utf-8")
    checkpoint = tmp_path if by_folder else index_path
    load_checkpoint_in_model(target, str(checkpoint), device_map=device_map)
    assert_same_state(target, expected)


def test_load_checkpoint_in_model_dtype_and_fp32_modules(tmp_path):
    source, target = make_models()
    expected = cloned_state(source)
    checkpoint = str(tmp_path / "weights.safetensors")
    save_file(source.state_dict(), checkpoint, metadata={"format": "pt"})
    load_checkpoint_in_model(
        target, checkpoint, device_map={"": "cpu"}, dtype="torch.float16", keep_in_fp32_modules=["linear1"]
    )
    assert target.linear1.weight.dtype == torch.float32
    assert target.linear1.bias.dtype == torch.float32
    assert torch.equal(target.linear1.weight, expected["linear1.weight"])
    assert target.linear2.weight.dtype == torch.float16
    assert target.batchnorm.weight.dtype == torch.float16
    assert target.batchnorm.running_mean.dtype == torch.float16
    assert target.batchnorm.num_batches_tracked.dtype == torch.int64
    assert torch.equal(target.linear2.weight, expected["linear2.weight"].to(torch.float16))


def test_load_checkpoint_in_model_offload_state_dict(tmp_path):
    source, target = make_models()
    expected = cloned_state(source)
    checkpoint = str(tmp_path / "weights.safetensors")
    save_file(source.state_dict(), checkpoint, metadata={"format": "pt"})
    load_checkpoint_in_model(target, checkpoint, device_map={"": "cpu"}, offload_state_dict=True)
    assert_same_state(target, expected)
    assert all(t.device == CPU for t in target.state_dict().values())


@pytest.mark.parametrize("offload_buffers", [False, True])
def test_load_checkpoint_in_model_disk_offload_writes_index(tmp_path, offload_buffers):
    source, target = make_models()
    expected = cloned_state(source)
    checkpoint = str(tmp_path / "weights.safetensors")
    save_file(source.state_dict(), checkpoint, metadata={"format": "pt"})
    offload_folder = tmp_path / "offload"
    load_checkpoint_in_model(
        target,
        checkpoint,
        device_map={"linear1": "cpu", "batchnorm": "disk", "linear2": "cpu"},
        offload_folder=str(offload_folder),
        offload_buffers=offload_buffers,
    )
    assert torch.equal(target.linear1.weight, expected["linear1.weight"])
    assert torch.equal(target.linear2.bias, expected["linear2.bias"])
    assert target.batchnorm.weight.device == META
    assert target.batchnorm.bias.device == META
    index = json.loads((offload_folder / "index.json").read_text(encoding="utf-8"))
    names = ["batchnorm.bias", "batchnorm.weight"]
    if offload_buffers:
        names += ["batchnorm.num_batches_tracked", "batchnorm.running_mean", "batchnorm.running_var"]
        assert target.batchnorm.running_mean.device == META
    else:
        assert target.batchnorm.running_mean.device == CPU
        assert torch.equal(target.batchnorm.running_mean, expected["batchnorm.running_mean"])
    assert sorted(index) == sorted(names)
    assert index["batchnorm.weight"] == {"dtype": "float32", "shape": [4]}
    assert sorted(os.listdir(str(offload_folder))) == sorted([f"{n}.dat" for n in names] + ["index.json"])


def test_load_checkpoint_in_model_skips_unexpected_keys(tmp_path):
    source, target = make_models()
    expected = cloned_state(source)
    state = dict(source.state_dict())
    state["extra.weight"] = torch.zeros(2)
    checkpoint = str(tmp_path / "weights.safetensors")
    save_file(state, checkpoint, metadata={"format": "pt"})
    load_checkpoint_in_model(target, checkpoint, device_map={"": "cpu"})
    assert_same_state(target, expected)


def test_load_checkpoint_in_model_refusals(tmp_path):
    source, target = make_models()
    before = cloned_state(target)
    checkpoint = str(tmp_path / "weights.safetensors")
    save_file(source.state_dict(), checkpoint, metadata={"format": "pt"})

    with pytest.raises(ValueError) as error:
        load_checkpoint_in_model(target, checkpoint, device_map={"": "disk"})
    assert str(error.value) == (
        "At least one of the model submodule will be offloaded to disk, please pass along an `offload_folder`."
    )

    missing = str(tmp_path / "nothing_here")
    with pytest.raises(ValueError) as error:
        load_checkpoint_in_model(target, missing)
    assert str(error.value) == (
        "`checkpoint` should be the path to a file containing a whole state dict, or the index of a sharded "
        f"checkpoint, or a folder containing a sharded checkpoint or the whole state dict, but got {missing}."
    )

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError) as error:
        load_checkpoint_in_model(target, str(empty))
    assert str(error.value) == (
        f"{empty} is not a folder containing a `.index.json` file or a pytorch_model.bin or a "
        "model.safetensors file"
    )

    (empty / "a.index.json").write_text("{}", encoding="utf-8")
    (empty / "b.index.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError) as error:
        load_checkpoint_in_model(target, str(empty))
    assert str(error.value) == f"{empty} containing more than one `.index.json` file, delete the irrelevant ones."

    single = nn.Linear(2, 2, bias=False)
    single_checkpoint = str(tmp_path / "single.safetensors")
    save_file(single.state_dict(), single_checkpoint, metadata={"format": "pt"})
    with pytest.raises(ValueError) as error:
        load_checkpoint_in_model(nn.Linear(2, 2, bias=False), single_checkpoint, device_map={"other": "cpu"})
    assert str(error.value) == "weight doesn't have any device set."

    # A refusal before anything was loaded leaves the model as it was.
    assert_same_state(target, before)


# infer_auto_device_map and get_balanced_memory on the processor and the disk


@pytest.mark.parametrize(
    "function",
    [infer_auto_device_map, accelerate.infer_auto_device_map, accelerate.utils.infer_auto_device_map],
    ids=["modeling", "accelerate", "utils"],
)
def test_infer_auto_device_map_cpu_and_disk(function):
    model = ModelForTest()
    assert function(model, max_memory={"cpu": 300}) == {"": "cpu"}
    assert function(model, max_memory={"cpu": "1KB"}) == {"": "cpu"}
    assert function(model, max_memory={"cpu": 200}) == {
        "linear1": "cpu",
        "batchnorm": "disk",
        "linear2": "disk",
    }
    assert function(model, max_memory={"cpu": 0}) == {"": "disk"}
    assert function(model, max_memory={"cpu": 200, "disk": 0}) == {
        "linear1": "cpu",
        "batchnorm": "disk",
        "linear2": "disk",
    }


def test_infer_auto_device_map_options():
    model = ModelForTest()
    assert infer_auto_device_map(model, max_memory={"cpu": 300}, clean_result=False) == {
        "linear1": "cpu",
        "batchnorm": "cpu",
        "linear2": "cpu",
    }
    # Half the size per float: what did not fit before now fits.
    assert infer_auto_device_map(model, max_memory={"cpu": 200}, dtype="float16") == {"": "cpu"}
    assert infer_auto_device_map(model, max_memory={"cpu": 200}, dtype=torch.float16, clean_result=False) == {
        "linear1": "cpu",
        "batchnorm": "cpu",
        "linear2": "cpu",
    }
    nested = Nested()
    assert infer_auto_device_map(nested, max_memory={"cpu": 200}) == {
        "model.linear1": "cpu",
        "model.batchnorm": "disk",
        "model.linear2": "disk",
    }
    assert infer_auto_device_map(nested, max_memory={"cpu": 200}, no_split_module_classes=["ModelForTest"]) == {
        "model": "disk"
    }
    assert infer_auto_device_map(nested, max_memory={"cpu": 200}, no_split_module_classes="ModelForTest") == {
        "model": "disk"
    }


def test_infer_auto_device_map_rejects_unknown_device():
    with pytest.raises(ValueError) as error:
        infer_auto_device_map(ModelForTest(), max_memory={"cpu": 300, "tape": 10})
    assert str(error.value) == (
        "Device tape is not recognized, available devices are integers(for GPU/XPU), 'mps', 'cpu' and 'disk'"
    )
    with pytest.raises(ValueError):
        infer_auto_device_map(ModelForTest(), max_memory={"cpu": "lots"})


def test_get_balanced_memory_without_accelerator_keys():
    model = ModelForTest()
    assert get_balanced_memory(model, max_memory={"cpu": 1000}) == {"cpu": 1000}
    assert get_balanced_memory(model, max_memory={"cpu": "1KiB"}) == {"cpu": 1024}
    # Devices without memory do not count.
    assert get_balanced_memory(model, max_memory={0: 0, 1: 0, "cpu": 100}) == {0: 0, 1: 0, "cpu": 100}
    with pytest.raises(ValueError) as error:
        get_balanced_memory(model, max_memory={"cpu": 300, "tape": 10})
    assert str(error.value) == (
        "Device tape is not recognized, available devices are integers(for GPU/XPU), 'mps', 'cpu' and 'disk'"
    )
