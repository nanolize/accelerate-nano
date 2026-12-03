"""Sizes, file sizes, tied parameters, tensors of a module and device maps (no device needed)."""

import warnings

import pytest
import torch
import torch.nn as nn

from accelerate.utils import compute_module_sizes as utils_compute_module_sizes
from accelerate.utils import convert_file_size_to_int as utils_convert_file_size_to_int
from accelerate.utils import named_module_tensors as utils_named_module_tensors
from accelerate.utils.modeling import (
    check_device_map,
    clean_device_map,
    compute_module_sizes,
    compute_module_total_buffer_size,
    convert_file_size_to_int,
    dtype_byte_size,
    find_tied_parameters,
    get_module_size_with_ties,
    get_non_persistent_buffers,
    named_module_tensors,
    retie_parameters,
    set_module_tensor_to_device,
)


class ModelForTest(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(3, 4)
        self.batchnorm = nn.BatchNorm1d(4)
        self.linear2 = nn.Linear(4, 5)


class ThreeLinears(nn.Module):
    """Three 4x4 linear layers; `ties` lists the layers whose weight is the one of linear1."""

    def __init__(self, ties=()):
        super().__init__()
        self.linear1 = nn.Linear(4, 4)
        self.linear2 = nn.Linear(4, 4)
        self.linear3 = nn.Linear(4, 4)
        for name in ties:
            getattr(self, name).weight = self.linear1.weight


class TwoTiedGroups(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(2, 2)
        self.b = nn.Linear(2, 2)
        self.c = nn.Linear(3, 3)
        self.d = nn.Linear(3, 3)
        self.b.weight = self.a.weight
        self.d.bias = self.c.bias


class WithBuffers(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2)
        self.register_buffer("kept", torch.zeros(3))
        self.register_buffer("dropped", torch.zeros(5), persistent=False)
        self.sub = nn.Module()
        self.sub.register_buffer("inner", torch.zeros(2), persistent=False)
        self.sub.register_buffer("inner_kept", torch.zeros(7))


ERROR = "`size` {} is not in a valid format. Use an integer for bytes, or a string with an unit (like '5.0GB')."


@pytest.mark.parametrize(
    "size, expected",
    [
        (0, 0),
        (12345, 12345),
        ("1KiB", 1024),
        ("1MiB", 1048576),
        ("1GiB", 1073741824),
        ("1gib", 1073741824),
        ("0.5KiB", 512),
        ("1KB", 1000),
        ("1MB", 1000000),
        ("5GB", 5000000000),
        ("1.5MB", 1500000),
        ("5.0GB", 5000000000),
        ("0KB", 0),
        # A lower-case final "b" means bits: an eighth of the bytes.
        ("1Kb", 125),
        ("1kb", 125),
        ("1Mb", 125000),
        ("1Gb", 125000000),
        ("1mB", 1000000),
    ],
)
def test_convert_file_size_to_int_values(size, expected):
    assert convert_file_size_to_int(size) == expected
    assert utils_convert_file_size_to_int(size) == expected


@pytest.mark.parametrize("size", [-1, "-1KB", "-2GiB", "100", "", "1TB", "xMB", "KiB", "1 bytes"])
def test_convert_file_size_to_int_rejects(size):
    with pytest.raises(ValueError) as error:
        convert_file_size_to_int(size)
    assert str(error.value) == ERROR.format(size)


def test_dtype_byte_size_values():
    assert dtype_byte_size(torch.bool) == 0.125
    assert dtype_byte_size(torch.uint8) == 1
    assert dtype_byte_size(torch.int8) == 1
    assert dtype_byte_size(torch.float16) == 2
    assert dtype_byte_size(torch.bfloat16) == 2
    assert dtype_byte_size(torch.int32) == 4
    assert dtype_byte_size(torch.float32) == 4
    assert dtype_byte_size(torch.float64) == 8
    assert dtype_byte_size(torch.int64) == 8
    assert dtype_byte_size(torch.complex128) == 16


def test_compute_module_sizes_default():
    sizes = compute_module_sizes(ModelForTest())
    assert dict(sizes) == {
        "": 236,
        "linear1": 64,
        "linear1.weight": 48,
        "linear1.bias": 16,
        "batchnorm": 72,
        "batchnorm.weight": 16,
        "batchnorm.bias": 16,
        "batchnorm.running_mean": 16,
        "batchnorm.running_var": 16,
        "batchnorm.num_batches_tracked": 8,
        "linear2": 100,
        "linear2.weight": 80,
        "linear2.bias": 20,
    }
    assert dict(utils_compute_module_sizes(ModelForTest())) == dict(sizes)


@pytest.mark.parametrize("dtype", [torch.float16, "float16", "torch.float16"])
def test_compute_module_sizes_smaller_dtype_keeps_integer_tensors(dtype):
    sizes = compute_module_sizes(ModelForTest(), dtype=dtype)
    assert sizes[""] == 122
    assert sizes["linear1"] == 32
    assert sizes["linear2"] == 50
    assert sizes["batchnorm"] == 40
    assert sizes["batchnorm.weight"] == 8
    # int64 is not converted, so its size stays.
    assert sizes["batchnorm.num_batches_tracked"] == 8


def test_compute_module_sizes_larger_dtype_does_not_grow():
    sizes = compute_module_sizes(ModelForTest(), dtype=torch.float64)
    assert sizes[""] == 236
    assert sizes["linear1.weight"] == 48


def test_compute_module_sizes_special_dtypes():
    sizes = compute_module_sizes(ModelForTest(), special_dtypes={"linear1.weight": "float16"})
    assert sizes["linear1.weight"] == 24
    assert sizes["linear1.bias"] == 16
    assert sizes["linear1"] == 40
    assert sizes[""] == 212
    # A special dtype wins over dtype, also where it is the larger one.
    sizes = compute_module_sizes(
        ModelForTest(), dtype=torch.float16, special_dtypes={"linear1.weight": torch.float64}
    )
    assert sizes["linear1.weight"] == 96
    assert sizes["linear1.bias"] == 8
    assert sizes[""] == 122 - 24 + 96


def test_compute_module_sizes_buffers_only():
    sizes = compute_module_sizes(ModelForTest(), buffers_only=True)
    assert dict(sizes) == {
        "": 40,
        "batchnorm": 40,
        "batchnorm.running_mean": 16,
        "batchnorm.running_var": 16,
        "batchnorm.num_batches_tracked": 8,
    }


def test_compute_module_sizes_counts_tied_weight_under_each_name():
    sizes = compute_module_sizes(ThreeLinears(ties=("linear2",)))
    # named_parameters gives a tied weight once: under its first name.
    assert sizes["linear1"] == 80
    assert sizes["linear2"] == 16
    assert sizes["linear3"] == 80
    assert sizes[""] == 176


def test_compute_module_sizes_of_module_without_tensors():
    assert dict(compute_module_sizes(nn.ReLU())) == {}
    assert compute_module_total_buffer_size(nn.ReLU()) == 0


def test_compute_module_total_buffer_size():
    assert compute_module_total_buffer_size(nn.Linear(3, 4)) == 0
    assert compute_module_total_buffer_size(ModelForTest()) == 40
    assert compute_module_total_buffer_size(ModelForTest(), dtype=torch.float16) == 24
    assert compute_module_total_buffer_size(ModelForTest(), dtype="float16") == 24
    assert (
        compute_module_total_buffer_size(
            ModelForTest(), special_dtypes={"batchnorm.running_mean": torch.float16}
        )
        == 32
    )


def test_get_module_size_with_ties_without_tied_params():
    assert get_module_size_with_ties([], 7, {"x": 1}, []) == (7, [], [])


def test_get_module_size_with_ties_adds_the_rest_of_the_tied_module():
    model = ThreeLinears(ties=("linear2",))
    module_sizes = {"linear2": 100, "linear2.weight": 80, "linear3": 60, "linear3.bias": 10}
    modules_to_treat = [("linear2", model.linear2), ("linear3", model.linear3)]
    size, names, modules = get_module_size_with_ties(["linear2.weight"], 5, module_sizes, modules_to_treat)
    assert size == 5 + 100 - 80
    assert names == ["linear2"]
    assert len(modules) == 1
    assert modules[0] == model.linear2

    size, names, modules = get_module_size_with_ties(
        ["linear2.weight", "linear3.bias"], 5, module_sizes, modules_to_treat
    )
    assert size == 5 + (100 - 80) + (60 - 10)
    assert names == ["linear2", "linear3"]
    assert len(modules) == 2
    assert modules[0] == model.linear2
    assert modules[1] == model.linear3


def test_get_module_size_with_ties_matches_whole_names_only():
    model = ThreeLinears()
    # "linear" is no prefix of "linear2.weight" as a module name; an exact name matches.
    module_sizes = {"linear2.weight": 80}
    modules_to_treat = [("linear", model.linear1), ("linear2.weight", model.linear2.weight)]
    size, names, modules = get_module_size_with_ties(["linear2.weight"], 3, module_sizes, modules_to_treat)
    assert size == 3
    assert names == ["linear2.weight"]
    assert len(modules) == 1


def test_clean_device_map_groups_and_keeps():
    assert clean_device_map({"a": 0}) == {"a": 0}
    assert clean_device_map({}) == {}
    assert clean_device_map({"a": 0, "b": 0, "c": 0}) == {"": 0}
    assert clean_device_map({"a": 0, "b": 1}) == {"a": 0, "b": 1}
    assert clean_device_map({"a.x": 0, "a.y": 0, "b": 1}) == {"a": 0, "b": 1}
    assert clean_device_map({"a.x.0": 0, "a.x.1": 0, "a.y": "cpu", "b.0": "disk", "b.1": "disk"}) == {
        "a.x": 0,
        "a.y": "cpu",
        "b": "disk",
    }
    # A name that only starts like another one is not regrouped with it.
    assert clean_device_map({"a.x": 0, "ab": 0, "c": 1}) == {"a.x": 0, "ab": 0, "c": 1}


def test_clean_device_map_changes_the_given_map():
    device_map = {"a.x": 0, "a.y": 0, "b": 1}
    result = clean_device_map(device_map)
    assert result == {"a": 0, "b": 1}
    assert device_map == {"a": 0, "b": 1}
    # Cleaning a clean map again changes nothing.
    assert clean_device_map(result) == {"a": 0, "b": 1}


def test_clean_device_map_module_name():
    device_map = {"a.x": 0, "a.y": 0, "b.x": 1, "b.y": 1}
    assert clean_device_map(device_map, module_name="a") == {"a": 0, "b.x": 1, "b.y": 1}


def test_check_device_map_accepts_full_maps():
    model = ModelForTest()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_device_map(model, {"": "cpu"}) is None
        assert check_device_map(model, {"linear1": "cpu", "batchnorm": "disk", "linear2": 0}) is None
    # The name of a tensor covers that tensor, and is reported as no submodule.
    with pytest.warns(UserWarning) as record:
        check_device_map(model, {"linear1.weight": 0, "linear1.bias": 1, "batchnorm": "cpu", "linear2": "disk"})
    assert [str(w.message) for w in record] == [
        "The following device_map keys do not match any submodules in the model: ['linear1.weight', 'linear1.bias']"
    ]


def test_check_device_map_names_missing_tensors():
    model = ModelForTest()
    with pytest.raises(ValueError) as error:
        check_device_map(model, {"linear1": 0, "linear2": 1})
    assert str(error.value) == (
        "The device_map provided does not give any device for the following parameters: "
        "batchnorm.weight, batchnorm.bias, batchnorm.running_mean, batchnorm.running_var, "
        "batchnorm.num_batches_tracked"
    )
    with pytest.warns(UserWarning), pytest.raises(ValueError) as error:
        check_device_map(model, {"linear1.weight": 0, "batchnorm": 0, "linear2": 1})
    assert str(error.value) == (
        "The device_map provided does not give any device for the following parameters: linear1.bias"
    )
    with pytest.raises(ValueError) as error:
        check_device_map(nn.Linear(2, 2), {})
    assert str(error.value) == (
        "The device_map provided does not give any device for the following parameters: weight, bias"
    )


def test_check_device_map_warns_about_unknown_keys():
    model = ModelForTest()
    with pytest.warns(UserWarning) as record:
        check_device_map(model, {"": 0, "nope": 1, "linear3.weight": 0})
    messages = [str(w.message) for w in record]
    assert messages == [
        "The following device_map keys do not match any submodules in the model: ['nope', 'linear3.weight']"
    ]
    # A prefix that is no module name covers nothing.
    with pytest.warns(UserWarning), pytest.raises(ValueError) as error:
        check_device_map(model, {"linear": 0, "batchnorm": 0})
    assert str(error.value) == (
        "The device_map provided does not give any device for the following parameters: "
        "linear1.weight, linear1.bias, linear2.weight, linear2.bias"
    )


def test_find_tied_parameters_none_and_groups():
    assert find_tied_parameters(ThreeLinears()) == []
    assert find_tied_parameters(nn.ReLU()) == []
    assert find_tied_parameters(ThreeLinears(ties=("linear2",))) == [["linear1.weight", "linear2.weight"]]
    assert find_tied_parameters(ThreeLinears(ties=("linear3",))) == [["linear1.weight", "linear3.weight"]]
    assert find_tied_parameters(ThreeLinears(ties=("linear2", "linear3"))) == [
        ["linear1.weight", "linear2.weight", "linear3.weight"]
    ]


def test_find_tied_parameters_two_groups():
    groups = find_tied_parameters(TwoTiedGroups())
    assert sorted(groups) == [["a.weight", "b.weight"], ["c.bias", "d.bias"]]


def test_find_tied_parameters_ignores_equal_but_separate_weights():
    model = ThreeLinears()
    set_module_tensor_to_device(model, "linear2.weight", "cpu", value=model.linear1.weight.detach().clone())
    assert torch.equal(model.linear1.weight, model.linear2.weight)
    assert find_tied_parameters(model) == []


def test_retie_parameters_ties_to_first_name():
    model = ThreeLinears()
    first = model.linear1.weight.detach().clone()
    assert find_tied_parameters(model) == []
    retie_parameters(model, [["linear1.weight", "linear2.weight", "linear3.weight"]])
    assert find_tied_parameters(model) == [["linear1.weight", "linear2.weight", "linear3.weight"]]
    assert torch.equal(model.linear2.weight, first)
    assert torch.equal(model.linear3.weight, first)
    # Doing it again changes nothing.
    retie_parameters(model, [["linear1.weight", "linear2.weight", "linear3.weight"]])
    assert find_tied_parameters(model) == [["linear1.weight", "linear2.weight", "linear3.weight"]]
    assert torch.equal(model.linear1.weight, first)


def test_retie_parameters_skips_meta_tensor_as_source():
    model = ThreeLinears()
    second = model.linear2.weight.detach().clone()
    set_module_tensor_to_device(model, "linear1.weight", "meta")
    retie_parameters(model, [["linear1.weight", "linear2.weight"]])
    assert model.linear1.weight.device == torch.device("cpu")
    assert torch.equal(model.linear1.weight, second)
    assert find_tied_parameters(model) == [["linear1.weight", "linear2.weight"]]


def test_retie_parameters_leaves_all_meta_group_and_empty_list():
    model = ThreeLinears()
    retie_parameters(model, [])
    assert find_tied_parameters(model) == []
    set_module_tensor_to_device(model, "linear1.weight", "meta")
    set_module_tensor_to_device(model, "linear2.weight", "meta")
    retie_parameters(model, [["linear1.weight", "linear2.weight"]])
    assert find_tied_parameters(model) == []
    assert model.linear1.weight.device == torch.device("meta")
    assert model.linear2.weight.device == torch.device("meta")


def test_named_module_tensors_options():
    model = WithBuffers()
    assert [n for n, _ in named_module_tensors(model)] == ["kept", "dropped"]
    assert [n for n, _ in utils_named_module_tensors(model)] == ["kept", "dropped"]
    assert [n for n, _ in named_module_tensors(model, include_buffers=False)] == []
    assert [n for n, _ in named_module_tensors(model, remove_non_persistent=True)] == ["kept"]
    assert [n for n, _ in named_module_tensors(model, recurse=True)] == [
        "linear.weight",
        "linear.bias",
        "kept",
        "dropped",
        "sub.inner",
        "sub.inner_kept",
    ]
    assert [n for n, _ in named_module_tensors(model, include_buffers=False, recurse=True)] == [
        "linear.weight",
        "linear.bias",
    ]
    assert [n for n, _ in named_module_tensors(model.linear)] == ["weight", "bias"]
    assert [n for n, _ in named_module_tensors(model.sub, remove_non_persistent=True)] == ["inner_kept"]


def test_named_module_tensors_yields_the_modules_tensors():
    model = WithBuffers()
    tensors = dict(named_module_tensors(model, recurse=True))
    assert tensors["dropped"].shape == (5,)
    assert tensors["sub.inner_kept"].shape == (7,)
    assert torch.equal(tensors["linear.weight"], model.linear.weight)
    assert isinstance(tensors["linear.weight"], nn.Parameter)


def test_get_non_persistent_buffers():
    model = WithBuffers()
    assert get_non_persistent_buffers(model) == {"dropped"}
    assert get_non_persistent_buffers(model, recurse=True) == {"dropped", "inner"}
    assert get_non_persistent_buffers(model.sub) == {"inner"}
    assert get_non_persistent_buffers(model.linear) == set()
    assert get_non_persistent_buffers(model.linear, recurse=True) == set()
    assert "sub.inner" in get_non_persistent_buffers(model, recurse=True, fqns=True)
    # fqns without recurse gives the module's own names.
    assert get_non_persistent_buffers(model, fqns=True) == {"dropped"}
    # Asking twice gives the same, and the module's buffers are as they were.
    assert get_non_persistent_buffers(model) == {"dropped"}
    assert sorted(model.state_dict()) == ["kept", "linear.bias", "linear.weight", "sub.inner_kept"]
