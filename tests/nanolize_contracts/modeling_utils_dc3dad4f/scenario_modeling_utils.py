"""Inputs whose outcome on the original is recorded: device maps, sizes and refusals on the processor."""

import torch
import torch.nn as nn
from safetensors.torch import save_file

from accelerate.big_modeling import cpu_offload
from accelerate.utils.modeling import (
    check_device_map,
    clean_device_map,
    compute_module_sizes,
    compute_module_total_buffer_size,
    convert_file_size_to_int,
    dtype_byte_size,
    find_tied_parameters,
    get_balanced_memory,
    get_non_persistent_buffers,
    get_state_dict_offloaded_model,
    infer_auto_device_map,
    load_checkpoint_in_model,
    load_state_dict,
    named_module_tensors,
    set_module_tensor_to_device,
)


class ModelForTest(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(3, 4)
        self.batchnorm = nn.BatchNorm1d(4)
        self.linear2 = nn.Linear(4, 5)


class Stack(nn.Module):
    def __init__(self, tie=False):
        super().__init__()
        self.embed = nn.Embedding(10, 8)
        self.block1 = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8))
        self.block2 = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8))
        self.head = nn.Linear(8, 10, bias=False)
        if tie:
            self.head.weight = self.embed.weight


def plain(device_map):
    return [[name, str(device)] for name, device in device_map.items()]


def filled_model(value):
    model = ModelForTest()
    with torch.no_grad():
        for tensor in model.state_dict().values():
            tensor.fill_(value)
    return model


def scenario_file_size_strings():
    sizes = ["3KiB", "2.5MiB", "0.25GiB", "7kB", "7Kb", "2.5mb", "1e3KB", " 4 MB", "1.9KB", "0.0001KB"]
    return [[size, convert_file_size_to_int(size)] for size in sizes]


def scenario_file_size_unknown_unit():
    return convert_file_size_to_int("12TB")


def scenario_dtype_byte_sizes():
    dtypes = [torch.bool, torch.uint8, torch.int16, torch.float16, torch.float32, torch.complex64, torch.float64]
    return [[str(dtype), dtype_byte_size(dtype)] for dtype in dtypes]


def scenario_module_sizes_of_stack():
    return sorted(compute_module_sizes(Stack()).items())


def scenario_module_sizes_of_tied_stack_int8():
    return sorted(compute_module_sizes(Stack(tie=True), dtype="int8").items())


def scenario_module_sizes_bool_dtype():
    return sorted(compute_module_sizes(ModelForTest(), dtype=torch.bool).items())


def scenario_total_buffer_size_special_dtype_bool():
    return compute_module_total_buffer_size(ModelForTest(), special_dtypes={"batchnorm.running_var": "bool"})


def scenario_tied_parameters_of_tied_stack():
    return find_tied_parameters(Stack(tie=True))


def scenario_named_tensors_of_batchnorm():
    module = nn.BatchNorm1d(2)
    return [[name, list(tensor.shape), str(tensor.dtype)] for name, tensor in named_module_tensors(module)]


def scenario_non_persistent_buffers_fqns_of_submodules():
    model = nn.Module()
    model.first = nn.Module()
    model.first.register_buffer("mask", torch.zeros(1), persistent=False)
    model.second = nn.Module()
    model.second.register_buffer("mask", torch.zeros(1), persistent=False)
    model.second.register_buffer("kept", torch.zeros(1))
    return [
        sorted(get_non_persistent_buffers(model)),
        sorted(get_non_persistent_buffers(model, recurse=True)),
        sorted(get_non_persistent_buffers(model, recurse=True, fqns=True)),
    ]


def scenario_three_level_device_map_cleaned():
    device_map = {"a.b.c": 0, "a.b.d": 0, "a.e": 0, "f.g": 1, "f.h": "cpu", "i": "disk", "j": "disk"}
    return sorted(clean_device_map(device_map).items())


def scenario_torch_device_values_map_cleaned():
    device_map = {"a.x": torch.device("cpu"), "a.y": torch.device("cpu"), "b": torch.device("meta")}
    return sorted((name, str(device)) for name, device in clean_device_map(device_map).items())


def scenario_empty_device_map_checked():
    return check_device_map(ModelForTest(), {})


def scenario_unknown_key_only_device_map_checked():
    return check_device_map(ModelForTest(), {"encoder": 0})


def scenario_tensorless_model_device_map_checked():
    return check_device_map(nn.ReLU(), {})


def scenario_set_tensor_buffer_wrong_shape():
    return set_module_tensor_to_device(ModelForTest(), "batchnorm.running_mean", "cpu", value=torch.zeros(2, 2))


def scenario_set_tensor_integer_value_into_float_parameter():
    model = ModelForTest()
    set_module_tensor_to_device(model, "linear1.bias", "cpu", value=torch.tensor([1, 2, 3, 4]))
    return [str(model.linear1.bias.dtype), model.linear1.bias.tolist(), model.linear1.bias.requires_grad]


def scenario_device_map_stack_verbose_cpu_then_disk():
    return plain(infer_auto_device_map(Stack(), max_memory={"cpu": 900}, verbose=True))


def scenario_device_map_tied_stack_verbose():
    return plain(infer_auto_device_map(Stack(tie=True), max_memory={"cpu": 900}, verbose=True))


def scenario_device_map_stack_not_cleaned():
    return plain(infer_auto_device_map(Stack(), max_memory={"cpu": 700}, clean_result=False))


def scenario_device_map_stack_no_split_sequential():
    return plain(infer_auto_device_map(Stack(), max_memory={"cpu": 900}, no_split_module_classes=["Sequential"]))


def scenario_device_map_stack_fallback_allocation():
    return plain(infer_auto_device_map(Stack(), max_memory={"cpu": 500}, fallback_allocation=True, verbose=True))


def scenario_device_map_special_dtypes():
    return plain(
        infer_auto_device_map(
            Stack(), max_memory={"cpu": 800}, dtype="float16", special_dtypes={"embed.weight": torch.float32}
        )
    )


def scenario_device_map_model_without_tensors():
    return plain(infer_auto_device_map(nn.ReLU(), max_memory={"cpu": 10}))


def scenario_balanced_memory_cpu_only_strings():
    return sorted(get_balanced_memory(Stack(), max_memory={"cpu": "2KiB"}).items())


def scenario_state_dict_of_offloaded_filled_model():
    model = filled_model(0.5)
    cpu_offload(model, execution_device="cpu")
    state_dict = get_state_dict_offloaded_model(model)
    return [[name, str(tensor.device), tensor.tolist()] for name, tensor in sorted(state_dict.items())]


def scenario_unknown_metadata_format_state_dict(tmp_path):
    path = str(tmp_path / "weights.safetensors")
    save_file({"w": torch.zeros(1)}, path, metadata={"format": "mlx"})
    try:
        load_state_dict(path)
    except OSError as error:
        return str(error).replace(str(tmp_path), "<tmp>")


def scenario_load_checkpoint_partial_checkpoint_keeps_other_weights(tmp_path):
    state = {k: v for k, v in filled_model(1.0).state_dict().items() if k.startswith("linear1")}
    path = str(tmp_path / "weights.safetensors")
    save_file(state, path, metadata={"format": "pt"})
    model = filled_model(0.25)
    load_checkpoint_in_model(model, path, device_map={"": "cpu"})
    return sorted((name, tensor.flatten()[0].item()) for name, tensor in model.state_dict().items())


def scenario_load_checkpoint_disk_without_offload_folder(tmp_path):
    path = str(tmp_path / "weights.safetensors")
    save_file(dict(filled_model(1.0).state_dict()), path, metadata={"format": "pt"})
    return load_checkpoint_in_model(ModelForTest(), path, device_map={"linear1": "cpu", "": "disk"})


def scenario_load_checkpoint_wrong_shape(tmp_path):
    path = str(tmp_path / "weights.safetensors")
    save_file({"weight": torch.zeros(3, 3)}, path, metadata={"format": "pt"})
    return load_checkpoint_in_model(nn.Linear(2, 2, bias=False), path, device_map={"": "cpu"})
