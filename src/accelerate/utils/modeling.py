# Copyright 2022 The HuggingFace Team. All rights reserved.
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
import contextlib
import gc
import inspect
import json
import logging
import os
import shutil
import tempfile
import warnings
from collections import OrderedDict, defaultdict
from functools import reduce
from typing import Optional, Union

import torch
from torch import distributed as dist
from torch import nn

from ..state import AcceleratorState
from .constants import SAFE_WEIGHTS_NAME, WEIGHTS_NAME
from .dataclasses import CustomDtype, DistributedType
from .imports import (
    get_torch_accelerator_backend,
    is_mlu_available,
    is_musa_available,
    is_npu_available,
    is_peft_available,
    is_sdaa_available,
    is_torch_xla_available,
    is_torchao_available,
    is_tqdm_available,
    is_xpu_available,
)
from .memory import clear_device_cache
from .offload import load_offloaded_weight, offload_weight, save_offload_index
from .tqdm import tqdm
from .versions import is_torch_version


if is_npu_available(check_device=False):
    import torch_npu  # noqa: F401

if is_mlu_available(check_device=False):
    import torch_mlu  # noqa: F401

if is_sdaa_available(check_device=False):
    import torch_sdaa  # noqa: F401

if is_musa_available(check_device=False):
    import torch_musa  # noqa: F401

from safetensors import safe_open
from safetensors.torch import load_file as safe_load_file


logger = logging.getLogger(__name__)

_META = ("meta", torch.device("meta"))
_BNB_PARAMS = ("Int8Params", "FP4Params", "Params4bit")
_TIE_WARNING = (
    "The model weights are not tied. Please use the `tie_weights` method before using the `infer_auto_device` function."
)
# decimal units count bits instead of bytes when written with a lowercase b
_SIZE_UNITS = {"GIB": 2**30, "MIB": 2**20, "KIB": 2**10, "GB": 10**9, "MB": 10**6, "KB": 10**3}


def _is_integer_dtype(tensor):
    return str(tensor.dtype).startswith(("torch.uint", "torch.int", "torch.bool"))


def _as_list(classes):
    if classes is None:
        return []
    return [classes] if isinstance(classes, str) else list(classes)


def is_peft_model(model):
    from .other import extract_model_from_parallel

    if is_peft_available():
        from peft import PeftModel

    return is_peft_available() and isinstance(extract_model_from_parallel(model), PeftModel)


def check_device_same(first_device, second_device):
    """Whether two `torch.device` are the same, an accelerator without index counting as its index 0."""
    if first_device.type != second_device.type:
        return False

    def indexed(device):
        return torch.device(device.type, index=0) if device.type != "cpu" and device.index is None else device

    return indexed(first_device) == indexed(second_device)


def convert_file_size_to_int(size: Union[int, str]):
    mem_size = -1
    err_msg = (
        f"`size` {size} is not in a valid format. Use an integer for bytes, or a string with an unit (like '5.0GB')."
    )
    try:
        if isinstance(size, int):
            mem_size = size
        else:
            upper = size.upper()
            for unit, factor in _SIZE_UNITS.items():
                if upper.endswith(unit):
                    mem_size = int(float(size[: -len(unit)]) * factor)
                    if len(unit) == 2 and size.endswith("b"):
                        mem_size //= 8
                    break
    except ValueError:
        raise ValueError(err_msg)
    if mem_size < 0:
        raise ValueError(err_msg)
    return mem_size


def dtype_byte_size(dtype: torch.dtype):
    if dtype == torch.bool:
        return 1 / 8
    if dtype == CustomDtype.INT2:
        return 1 / 4
    if dtype == CustomDtype.INT4:
        return 1 / 2
    if dtype == CustomDtype.FP8:
        return 1
    return dtype.itemsize


def id_tensor_storage(tensor):
    """(device, storage pointer, storage size in bytes): equal for tensors sharing one storage."""
    try:
        storage = tensor.untyped_storage()
        return tensor.device, storage.data_ptr(), storage.nbytes()
    except Exception:
        # torch < 2.0, and tensors (XLA) whose storage is not reachable
        try:
            return tensor.device, tensor.storage().data_ptr(), tensor.storage().size() * tensor.element_size()
        except NotImplementedError:
            return tensor.device, 0, tensor.nelement() * tensor.element_size()


def normalize_device(device):
    """Gives an integer device index the device type of the current non-CUDA accelerator."""
    if device == "npu":
        return "npu:0"
    if isinstance(device, int):
        device_type, _ = get_torch_accelerator_backend(check_available=False)
        if device_type == "hpu":
            return "hpu"
        if device_type not in (None, "cuda"):
            return f"{device_type}:{device}"
    return device


def set_module_tensor_to_device(
    module: nn.Module,
    tensor_name: str,
    device: Union[int, str, torch.device],
    value: Optional[torch.Tensor] = None,
    dtype: Optional[Union[str, torch.dtype]] = None,
    fp16_statistics: Optional[torch.HalfTensor] = None,
    tied_params_map: Optional[dict[int, dict[torch.device, torch.Tensor]]] = None,
    non_blocking: bool = False,
    clear_cache: bool = True,
):
    """`tied_params_map` maps the data pointer of a tied tensor to its copies per device; it is read and filled."""
    *path, tensor_name = tensor_name.split(".")
    for split in path:
        new_module = getattr(module, split)
        if new_module is None:
            raise ValueError(f"{module} has no attribute {split}.")
        module = new_module

    is_buffer = tensor_name in module._buffers
    if tensor_name not in module._parameters and not is_buffer:
        raise ValueError(f"{module} does not have a parameter or a buffer named {tensor_name}.")
    old_value = getattr(module, tensor_name)
    device = normalize_device(device)

    if tied_params_map is not None:
        for tensor in (value, old_value):
            if tensor is not None and device in tied_params_map.get(tensor.data_ptr(), ()):
                module._parameters[tensor_name] = tied_params_map[tensor.data_ptr()][device]
                return

    if old_value.device == torch.device("meta") and device not in _META and value is None:
        raise ValueError(f"{tensor_name} is on the meta device, we need a `value` to put in on {device}.")

    param = module._parameters.get(tensor_name)
    param_cls = type(param)

    if value is not None:
        # bitsandbytes 4bit weights are serialized with another shape than the module has
        if old_value.shape != value.shape and param_cls.__name__ != "Params4bit":
            raise ValueError(
                f'Trying to set a tensor of shape {value.shape} in "{tensor_name}" (which has shape {old_value.shape}), this looks incorrect.'
            )
        if dtype is None:
            value = value.to(old_value.dtype, non_blocking=non_blocking)
        elif not _is_integer_dtype(value):
            value = value.to(dtype, non_blocking=non_blocking)

    device_quantization = None
    with torch.no_grad():
        # bitsandbytes parameters are quantized when they move to the accelerator: fill them on the CPU first
        if (
            param is not None
            and param.device.type not in ("cuda", "xpu")
            and torch.device(device).type in ("cuda", "xpu")
            and param_cls.__name__ in _BNB_PARAMS
        ):
            device_quantization = device
            device = "cpu"
        if "xpu" in str(device) and not is_xpu_available():
            raise ValueError(f'{device} is not available, you should use device="cpu" instead')
        if value is None:
            new_value = old_value.to(device, non_blocking=non_blocking)
            if dtype is not None and device in _META:
                if not _is_integer_dtype(old_value):
                    new_value = new_value.to(dtype, non_blocking=non_blocking)
                if not is_buffer:
                    module._parameters[tensor_name] = param_cls(new_value, requires_grad=old_value.requires_grad)
        elif isinstance(value, torch.Tensor):
            new_value = value.to(device, non_blocking=non_blocking)
        else:
            new_value = torch.tensor(value, device=device)
        if device_quantization is not None:
            device = device_quantization
        if is_buffer:
            module._buffers[tensor_name] = new_value
        elif value is not None or not check_device_same(torch.device(device), module._parameters[tensor_name].device):
            current = module._parameters[tensor_name]
            param_cls = type(current)
            cls_name = param_cls.__name__
            requires_grad = old_value.requires_grad
            kwargs = current.__dict__
            is_hf_initialized = kwargs.pop("_is_hf_initialized", None)
            if cls_name in _BNB_PARAMS:
                if cls_name == "Int8Params" and new_value.dtype == torch.float32:
                    # downcast to fp16 in case the weights were loaded as fp32
                    new_value = new_value.to(torch.float16, non_blocking=non_blocking)
                if device == "cpu" and cls_name == "Int8Params":
                    # quantize on device 0, then serialize the quantized weights on the CPU
                    new_value = param_cls(new_value, requires_grad=requires_grad, **kwargs).to(0).to("cpu")
                    new_value.CB = new_value.CB.to("cpu")
                    new_value.SCB = new_value.SCB.to("cpu")
                else:
                    new_value = param_cls(new_value, requires_grad=requires_grad, **kwargs).to(
                        device, non_blocking=non_blocking
                    )
            elif cls_name in ["QTensor", "QBitsTensor"]:
                new_value = torch.nn.Parameter(new_value, requires_grad=requires_grad).to(
                    device, non_blocking=non_blocking
                )
            elif cls_name in ["AffineQuantizedTensor"] or "torchao" in getattr(param_cls, "__module__", ""):
                new_value = new_value.to(device, non_blocking=non_blocking)
            else:
                new_value = param_cls(new_value, requires_grad=requires_grad).to(device, non_blocking=non_blocking)
            if is_hf_initialized is not None:
                new_value._is_hf_initialized = is_hf_initialized

            module._parameters[tensor_name] = new_value
            if fp16_statistics is not None:
                module._parameters[tensor_name].SCB = fp16_statistics.to(device, non_blocking=non_blocking)
                del fp16_statistics
            # moving a not yet quantized bitsandbytes layer to the accelerator quantizes it
            if (
                module.__class__.__name__ == "Linear8bitLt"
                and getattr(module.weight, "SCB", None) is None
                and str(module.weight.device) != "meta"
            ):
                device_index = torch.device(device).index if torch.device(device).type in ["cuda", "xpu"] else None
                if not getattr(module.weight, "SCB", None) and device_index is not None:
                    if module.bias is not None and module.bias.device.type != "meta":
                        module = module.to(device_index)
                    elif module.bias is None:
                        module = module.to(device_index)
            elif (
                module.__class__.__name__ == "Linear4bit"
                and getattr(module.weight, "quant_state", None) is None
                and str(module.weight.device) != "meta"
            ):
                device_index = torch.device(device).index if torch.device(device).type in ["cuda", "xpu"] else None
                if not getattr(module.weight, "quant_state", None) and device_index is not None:
                    module.weight = module.weight.to(device_index)

    if clear_cache and device not in ("cpu", "meta"):
        clear_device_cache()

    if tied_params_map is not None:
        for tensor in (old_value, value):
            if tensor is not None and device not in tied_params_map.get(tensor.data_ptr(), (device,)):
                tied_params_map[tensor.data_ptr()][device] = new_value
                break


def _get_parameter_id(param):
    """An id that parameters sharing their memory have in common."""
    if param.is_meta:
        return id(param)
    if is_torchao_available():
        from torchao.float8.fsdp_utils import WeightWithDynamicFloat8CastTensor

        if isinstance(param, WeightWithDynamicFloat8CastTensor):
            return param._tensor.data_ptr()
    if torch.distributed.is_available():
        from torch.distributed.tensor import DTensor

        if isinstance(param, DTensor):
            return param._local_tensor.data_ptr()
    return param.data_ptr()


def named_module_tensors(
    module: nn.Module, include_buffers: bool = True, recurse: bool = False, remove_non_persistent: bool = False
):
    yield from module.named_parameters(recurse=recurse)

    if include_buffers:
        skipped = get_non_persistent_buffers(module, recurse=recurse) if remove_non_persistent else ()
        for name, buffer in module.named_buffers(recurse=recurse):
            if name not in skipped:
                yield name, buffer


def get_non_persistent_buffers(module: nn.Module, recurse: bool = False, fqns: bool = False):
    names = set(module._non_persistent_buffers_set)
    if recurse:
        for n, m in module.named_modules():
            names |= {f"{n}.{b}" if fqns else b for b in m._non_persistent_buffers_set}
    return names


def check_tied_parameters_in_config(model):
    if "PreTrainedModel" not in [c.__name__ for c in inspect.getmro(model.__class__)]:
        return False
    config = model.config if hasattr(model, "config") else None
    decoder_config = config
    if config is not None and hasattr(config, "get_text_config"):
        decoder_config = config.get_text_config(decoder=True)
    return any(
        [
            decoder_config is not None
            and getattr(decoder_config, "tie_word_embeddings", False)
            and model.get_output_embeddings(),
            hasattr(model, "config")
            and getattr(config, "is_encoder_decoder", False)
            and getattr(config, "tie_encoder_decoder", False),
            any(hasattr(module, "_tie_weights") for module in model.modules()),
        ]
    )


def _get_param_device(param, device_map):
    while param not in device_map:
        if not param:
            raise ValueError(f"The `device_map` does not contain the module {param}.")
        param = param.rpartition(".")[0]
    return device_map[param]


def check_tied_parameters_on_same_device(tied_params, device_map):
    for tie_param in tied_params:
        tie_param_devices = {param: _get_param_device(param, device_map) for param in tie_param}
        if len(set(tie_param_devices.values())) > 1:
            logger.warning(
                f"Tied parameters are on different devices: {tie_param_devices}. "
                "Please modify your custom device map or set `device_map='auto'`. "
            )


def find_tied_parameters(model: torch.nn.Module, **kwargs) -> list[list[str]]:
    first_names = {id(param): name for name, param in model.named_parameters()}
    groups = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        if first_names[id(param)] != name:
            groups.setdefault(first_names[id(param)], []).append(name)
    return [sorted([weight, *tied]) for weight, tied in groups.items()]


def _parent_and_attribute(model, name):
    *path, attribute = name.split(".")
    return reduce(getattr, path, model), attribute


def retie_parameters(model, tied_params):
    for tied_group in tied_params:
        targets = [_parent_and_attribute(model, name) for name in tied_group]
        params = (getattr(module, attribute) for module, attribute in targets)
        param_to_tie = next((p for p in params if p.device != torch.device("meta")), None)
        if param_to_tie is not None:
            for module, attribute in targets:
                setattr(module, attribute, param_to_tie)


def _get_proper_dtype(dtype):
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype.replace("torch.", ""))
    return dtype


def compute_module_sizes(
    model: nn.Module,
    dtype: Optional[Union[str, torch.device]] = None,
    special_dtypes: Optional[dict[str, Union[str, torch.device]]] = None,
    buffers_only: bool = False,
):
    """Sizes in bytes by name of tensor and of module ("" is the model), as the weights would have in `dtype`."""
    if dtype is not None:
        dtype_size = dtype_byte_size(_get_proper_dtype(dtype))
    special_sizes = {k: dtype_byte_size(_get_proper_dtype(v)) for k, v in (special_dtypes or {}).items()}
    module_sizes = defaultdict(int)
    tensors = model.named_buffers(recurse=True) if buffers_only else named_module_tensors(model, recurse=True)
    for name, tensor in tensors:
        if name in special_sizes:
            itemsize = special_sizes[name]
        else:
            itemsize = dtype_byte_size(tensor.dtype)
            if dtype is not None and not _is_integer_dtype(tensor):
                itemsize = min(dtype_size, itemsize)
        size = tensor.numel() * itemsize
        name_parts = name.split(".")
        for depth in range(len(name_parts) + 1):
            module_sizes[".".join(name_parts[:depth])] += size
    return module_sizes


def compute_module_total_buffer_size(
    model: nn.Module,
    dtype: Optional[Union[str, torch.device]] = None,
    special_dtypes: Optional[dict[str, Union[str, torch.device]]] = None,
):
    return compute_module_sizes(model, dtype=dtype, special_dtypes=special_dtypes, buffers_only=True).get("", 0)


def get_max_layer_size(modules, module_sizes, no_split_module_classes):
    """Size and names of the largest of the layers: the modules without children or of a class not to split."""
    max_size = 0
    layer_names = []
    modules_to_treat = modules[::-1]
    while modules_to_treat:
        module_name, module = modules_to_treat.pop()
        children = list(module.named_children()) if isinstance(module, torch.nn.Module) else []
        if children and module.__class__.__name__ not in no_split_module_classes:
            modules_to_treat += [(f"{module_name}.{n}", v) for n, v in reversed(children)]
            continue
        size = module_sizes[module_name]
        if size > max_size:
            max_size = size
            layer_names = [module_name]
        elif size == max_size:
            layer_names.append(module_name)
    return max_size, layer_names


def get_accelerator_free_memory(device_module, device_index):
    if device_module is torch.accelerator:
        if hasattr(device_module, "get_memory_info"):
            return device_module.get_memory_info(device_index)[0]
        device = torch.accelerator.current_accelerator()
        device_module = torch.get_device_module(device)
        if device.type == "tpu":
            properties = device_module.get_device_properties(device_index)
            total_memory = getattr(properties, "hbm_bytes_per_device", None)
            if total_memory is None:
                total_memory = properties.total_memory
            allocated_memory = torch.accelerator.memory_allocated(device_index)
            return max(0, int(total_memory) - allocated_memory)
    return device_module.mem_get_info(device_index)[0]


def get_max_memory(max_memory=None):
    """The memory in bytes of each device (indices, then "mps", "cpu", "disk"); measured when `max_memory` is None."""
    import psutil

    device_type, device_module = get_torch_accelerator_backend()
    num_devices = 0
    if device_type not in (None, "mps"):
        num_devices = device_module.device_count()
    devices = list(range(num_devices))
    if device_type == "tpu":
        devices = [torch.accelerator.current_device_index()]

    if max_memory is None:
        max_memory = {}
        is_integrated_cuda = False
        for i in devices:
            try:
                # makes sure the device is initialized, or its free memory is not known
                _ = torch.tensor(0, device=f"{device_type}:{i}")
                max_memory[i] = get_accelerator_free_memory(device_module, i)
                if device_type == "cuda":
                    properties = device_module.get_device_properties(i)
                    is_integrated_cuda = is_integrated_cuda or getattr(properties, "is_integrated", False)
            except Exception as error:
                logger.info(f"Could not determine memory for {device_type}:{i}: {error}")
        if device_type == "mps":
            max_memory["mps"] = psutil.virtual_memory().available
        elif not is_integrated_cuda:
            # an integrated GPU shares its memory with the CPU
            max_memory["cpu"] = psutil.virtual_memory().available
        return max_memory

    for key in max_memory:
        if isinstance(max_memory[key], str):
            max_memory[key] = convert_file_size_to_int(max_memory[key])

    gpu_devices = sorted(k for k in max_memory if isinstance(k, int))
    for device in gpu_devices:
        if device not in devices:
            logger.warning(f"Device {device} is not available, available devices are {devices}")
    all_devices = gpu_devices + [k for k in ["mps", "cpu", "disk"] if k in max_memory]
    for k in max_memory:
        if k not in all_devices:
            raise ValueError(
                f"Device {k} is not recognized, available devices are integers(for GPU/XPU), 'mps', 'cpu' and 'disk'"
            )
    return {k: max_memory[k] for k in all_devices}


def clean_device_map(device_map: dict[str, Union[int, str, torch.device]], module_name: str = ""):
    """Merges in place the entries of the submodules of a module that are all on one device."""
    prefix = f"{module_name}." if module_name else ""
    keys = [k for k in device_map if k.startswith(prefix)]
    values = [device_map[k] for k in keys]
    if len(set(values)) == 1 and len(values) > 1:
        for k in keys:
            del device_map[k]
        device_map[module_name] = values[0]

    depth = module_name.count(".") + 2 if module_name else 1
    children = {
        ".".join(k.split(".")[:depth]) for k in device_map if k.startswith(prefix) and len(k) > len(module_name)
    }
    for child in children:
        clean_device_map(device_map, module_name=child)
    return device_map


def load_offloaded_weights(model, index, offload_folder):
    if not index:
        return
    for param_name, metadata in index.items():
        if "SCB" in param_name:
            continue
        fp16_statistics = None
        scb_name = param_name.replace("weight", "SCB")
        if "weight" in param_name and scb_name in index:
            fp16_statistics = load_offloaded_weight(os.path.join(offload_folder, f"{scb_name}.dat"), index[scb_name])
        weight = load_offloaded_weight(os.path.join(offload_folder, f"{param_name}.dat"), metadata)
        set_module_tensor_to_device(model, param_name, "cpu", value=weight, fp16_statistics=fp16_statistics)


def get_module_leaves(module_sizes):
    parents = {name.rpartition(".")[0] for name in module_sizes if "." in name}
    return [name for name in module_sizes if name and name not in parents]


def get_balanced_memory(
    model: nn.Module,
    max_memory: Optional[dict[Union[int, str], Union[int, str]]] = None,
    no_split_module_classes: Optional[list[str]] = None,
    dtype: Optional[Union[str, torch.dtype]] = None,
    special_dtypes: Optional[dict[str, Union[str, torch.device]]] = None,
    low_zero: bool = False,
):
    user_not_set_max_memory = max_memory is None
    max_memory = get_max_memory(max_memory)

    expected_device_type, _ = get_torch_accelerator_backend()
    num_devices = len(
        [
            d
            for d in max_memory
            if (isinstance(d, int) or torch.device(d).type == expected_device_type) and max_memory[d] > 0
        ]
    )
    if num_devices == 0:
        return max_memory

    if num_devices == 1:
        low_zero = False
        if user_not_set_max_memory:
            for key in max_memory:
                if isinstance(key, int):
                    max_memory[key] *= 0.9  # leaves room for the inputs and the activations
                    logger.info(
                        f"We will use 90% of the memory on device {key} for storing the model, and 10% for the buffer to avoid OOM. "
                        "You can set `max_memory` in to a higher value to use more memory (at your own risk)."
                    )
                    break

    module_sizes = compute_module_sizes(model, dtype=dtype, special_dtypes=special_dtypes)
    total_size = module_sizes[""]
    per_gpu = total_size // (num_devices - 1 if low_zero else num_devices)

    # Each device needs room for one more block that may not be split and comes whole.
    no_split_module_classes = _as_list(no_split_module_classes)
    no_split_children = {}
    if no_split_module_classes:
        for name, size in module_sizes.items():
            if name == "":
                continue
            class_name = reduce(getattr, name.split("."), model).__class__.__name__
            if class_name in no_split_module_classes:
                no_split_children.setdefault(class_name, size)
            if set(no_split_children) == set(no_split_module_classes):
                break
    buffer = max(no_split_children.values(), default=0)

    # The leaves are the tensors: the mean is taken over the smallest modules holding them.
    leaves = set(get_module_leaves(module_sizes))
    module_sizes = {n: v for n, v in module_sizes.items() if n not in leaves}
    leaves = get_module_leaves(module_sizes)
    mean_leaves = int(sum(module_sizes[n] for n in leaves) / max(len(leaves), 1))
    per_gpu += int(1.25 * max(buffer, mean_leaves))

    gpus_idx_list = sorted(d for d, mem in max_memory.items() if isinstance(d, int) and mem > 0)
    # The last device keeps its memory, for the weights that go over the budget of the others.
    for idx in gpus_idx_list[:-1]:
        max_memory[idx] = min(max_memory[0] if low_zero and idx == 0 else per_gpu, max_memory[idx])

    if low_zero:
        min_zero = max(0, total_size - sum(max_memory[i] for i in gpus_idx_list[1:]))
        max_memory[0] = min(min_zero, max_memory[0])

    return max_memory


def _top_level_tensors_and_modules(model):
    return [*model.named_parameters(recurse=False), *model.named_children(), *model.named_buffers(recurse=False)]


def calculate_maximum_sizes(model):
    sizes = compute_module_sizes(model)
    no_split_modules = getattr(model, "_no_split_modules", None) or []
    largest_layer = get_max_layer_size(_top_level_tensors_and_modules(model), sizes, no_split_modules)
    return sizes[""], largest_layer


def _split_module(name, module, no_split_module_classes):
    """The named direct parameters and children of `module`, or None for one that cannot be split."""
    if isinstance(module, torch.Tensor) or module.__class__.__name__ in no_split_module_classes:
        return None
    children = list(module.named_children())
    if not children:
        return None
    return [(f"{name}.{n}", v) for n, v in [*module.named_parameters(recurse=False), *children]]


def _tied_params_outside(name, tied_parameters):
    """The tied groups that `name` holds a part of, and their parameters that are not in `name`."""
    prefix = name + "."
    groups = [
        group
        for group in tied_parameters
        if any(prefix in k + "." for k in group) and not all(prefix in k + "." for k in group)
    ]
    return groups, [p for group in groups for p in group if prefix not in p + "."]


def get_module_size_with_ties(
    tied_params,
    module_size,
    module_sizes,
    modules_to_treat,
) -> tuple[int, list[str], list[nn.Module]]:
    """Adds to `module_size` the modules of `modules_to_treat` that hold `tied_params`, counting these once."""
    tied_module_names = []
    tied_modules = []
    for tied_param in tied_params:
        tied_name, tied_module = [
            (n, m) for n, m in modules_to_treat if tied_param == n or tied_param.startswith(n + ".")
        ][0]
        tied_module_names.append(tied_name)
        tied_modules.append(tied_module)
        module_size += module_sizes[tied_name] - module_sizes[tied_param]
    return module_size, tied_module_names, tied_modules


def fallback_allocate(modules, module_sizes, size_limit, no_split_module_classes=None, tied_parameters=None):
    """Searches `modules` and their children for one that fits `size_limit`: (its name, itself, the other
    modules with its parents split), or (None, None, modules)."""
    try:
        size_limit = convert_file_size_to_int(size_limit)
    except ValueError:
        return None, None, modules
    no_split_module_classes = no_split_module_classes or []
    tied_parameters = tied_parameters or []

    modules_to_search = modules.copy()
    while True:
        if not modules_to_search:
            return None, None, modules
        name, module = modules_to_search.pop(0)
        tied_params = _tied_params_outside(name, tied_parameters)[1]
        if get_module_size_with_ties(tied_params, module_sizes[name], module_sizes, modules_to_search)[0] <= size_limit:
            break
        modules_to_search = (_split_module(name, module, no_split_module_classes) or []) + modules_to_search

    current_names = [n for n, _ in modules]
    for dot_index in [i for i, c in enumerate(name) if c == "."]:
        parent_name = name[:dot_index]
        if parent_name in current_names:
            idx = current_names.index(parent_name)
            parent = modules[idx][1]
            children = [*parent.named_parameters(recurse=False), *parent.named_children()]
            modules = modules[:idx] + [(f"{parent_name}.{n}", v) for n, v in children] + modules[idx + 1 :]
            current_names = [n for n, _ in modules]

    name, module = modules.pop(current_names.index(name))
    return name, module, modules


def infer_auto_device_map(
    model: nn.Module,
    max_memory: Optional[dict[Union[int, str], Union[int, str]]] = None,
    no_split_module_classes: Optional[list[str]] = None,
    dtype: Optional[Union[str, torch.dtype]] = None,
    special_dtypes: Optional[dict[str, Union[str, torch.dtype]]] = None,
    verbose: bool = False,
    clean_result: bool = True,
    offload_buffers: bool = False,
    fallback_allocation: bool = False,
):
    max_memory = get_max_memory(max_memory)
    no_split_module_classes = _as_list(no_split_module_classes)

    devices = list(max_memory.keys())
    if "disk" not in devices:
        devices.append("disk")
    gpus = [device for device in devices if device not in ["cpu", "disk"]]

    # The main devices run the layers of the other devices too, so they keep room for the largest layer.
    if "mps" in gpus:
        main_devices = ["mps"]
    elif gpus:
        main_devices = [gpus[0], "cpu"]
    else:
        main_devices = ["cpu"]

    module_sizes = compute_module_sizes(model, dtype=dtype, special_dtypes=special_dtypes)
    tied_parameters = find_tied_parameters(model)
    if check_tied_parameters_in_config(model) and len(tied_parameters) == 0:
        logger.warning(_TIE_WARNING)

    modules_to_treat = _top_level_tensors_and_modules(model)

    device_map = OrderedDict()
    current_device = 0
    device_memory_used = dict.fromkeys(devices, 0)
    device_buffer_sizes = {}
    device_minimum_assignment_memory = {}

    def remaining_max_layer_size():
        return get_max_layer_size(
            [(n, m) for n, m in modules_to_treat if isinstance(m, torch.nn.Module)],
            module_sizes,
            no_split_module_classes,
        )

    max_layer_size, max_layer_names = get_max_layer_size(modules_to_treat, module_sizes, no_split_module_classes)

    while modules_to_treat:
        name, module = modules_to_treat.pop(0)
        if verbose:
            print(f"\nTreating module {name}.")
        max_layer_names = [n for n in max_layer_names if n != name and not n.startswith(name + ".")]
        if not max_layer_names:
            max_layer_size, max_layer_names = remaining_max_layer_size()
        module_size = module_sizes[name]

        tied_param_groups, tied_params = _tied_params_outside(name, tied_parameters)
        if verbose and tied_param_groups:
            print(f"  Found the relevant tied param groups {tied_param_groups}")
        if verbose and tied_params:
            print(f"  So those parameters need to be taken into account {tied_params}")

        device = devices[current_device]
        current_max_size = max_memory[device] if device != "disk" else None
        current_memory_reserved = 0
        if device in main_devices:
            current_max_size = current_max_size - max_layer_size
            current_memory_reserved = max_layer_size
        used = device_memory_used[device]

        module_size_with_ties, tied_module_names, tied_modules = get_module_size_with_ties(
            tied_params, module_size, module_sizes, modules_to_treat
        )

        if current_max_size is None or used + module_size_with_ties <= current_max_size:
            if verbose:
                output = f"Putting {name}"
                output += f" and {tied_module_names}" if tied_module_names else f" (size={module_size})"
                if current_max_size is not None:
                    output += f" (available={current_max_size - used})"
                print(output + f" on {device}.")

            device_memory_used[device] += module_size_with_ties
            device_map[name] = device
            for tied_module_name in tied_module_names:
                modules_to_treat = [m for m in modules_to_treat if m[0] != tied_module_name]
                device_map[tied_module_name] = device

            # Buffers stay on the execution device unless they are offloaded too.
            if not offload_buffers and isinstance(module, nn.Module):
                device_buffer_sizes[device] = device_buffer_sizes.get(device, 0) + compute_module_total_buffer_size(
                    module, dtype=dtype, special_dtypes=special_dtypes
                )
            continue

        if tied_params and used + module_size <= current_max_size:
            # The module alone fits: split one of the tied modules and try again.
            if verbose:
                print(
                    f"Not enough space on {device} to put {name} and {tied_module_names} (space "
                    f"available {current_max_size - used}, needed size {module_size_with_ties})."
                )
            for tied_module_name, tied_module in zip(tied_module_names, tied_modules):
                tied_module_children = _split_module(tied_module_name, tied_module, no_split_module_classes)
                if tied_module_children is None:
                    continue
                if verbose:
                    print(f"Splitting {tied_module_name}.")
                idx = [n for n, _ in modules_to_treat].index(tied_module_name)
                modules_to_treat = (
                    [(name, module)] + modules_to_treat[:idx] + tied_module_children + modules_to_treat[idx + 1 :]
                )
                max_layer_size, max_layer_names = remaining_max_layer_size()
                break
            else:
                tied_module_children = None
                if verbose:
                    print("None of the tied module can be split, going to the next device.")
            if tied_module_children is not None:
                continue

        if used + module_size >= current_max_size:
            modules_children = _split_module(name, module, no_split_module_classes)
            if verbose:
                print(
                    f"Not enough space on {device} to put {name} (space available "
                    f"{current_max_size - used}, module size {module_size})."
                )
            if modules_children is None:
                if verbose:
                    print("This module cannot be split, going to the next device.")
            else:
                if verbose:
                    print(f"Splitting {name}.")
                modules_to_treat = modules_children + modules_to_treat
                max_layer_size, max_layer_names = remaining_max_layer_size()
                continue

        if used == 0 and fallback_allocation and device != "disk":
            # Nothing is on this device yet: look for any later module that fits before giving it up.
            current_max_size = max_memory[device] - max(max_layer_size, module_size_with_ties)
            fallback_module_name, fallback_module, remaining_modules = fallback_allocate(
                modules_to_treat, module_sizes, current_max_size - used, no_split_module_classes, tied_parameters
            )
            if fallback_module is not None:
                modules_to_treat = [(fallback_module_name, fallback_module), (name, module)] + remaining_modules
                continue

        if used == 0:
            device_minimum_assignment_memory[device] = module_size_with_ties + current_memory_reserved

        device_memory_used[device] = used + current_memory_reserved
        current_device += 1
        modules_to_treat = [(name, module)] + modules_to_treat

    device_memory_used = {device: mem for device, mem in device_memory_used.items() if mem > 0}

    if clean_result:
        device_map = clean_device_map(device_map)

    non_gpu_buffer_size = device_buffer_sizes.get("cpu", 0) + device_buffer_sizes.get("disk", 0)
    if non_gpu_buffer_size > 0 and not offload_buffers:
        is_buffer_fit_any_gpu = any(
            gpu_max_memory >= non_gpu_buffer_size + device_memory_used.get(gpu_device, 0)
            for gpu_device, gpu_max_memory in max_memory.items()
            if gpu_device not in ("cpu", "disk")
        )
        if len(gpus) > 0 and not is_buffer_fit_any_gpu:
            warnings.warn(
                f"Current model requires {non_gpu_buffer_size} bytes of buffer for offloaded layers, which seems does "
                f"not fit any GPU's remaining memory. If you are experiencing a OOM later, please consider using "
                f"offload_buffers=True."
            )

    if device_minimum_assignment_memory:
        devices_info = "\n".join(
            f"  - {device}: {mem} bytes required" for device, mem in device_minimum_assignment_memory.items()
        )
        logger.info(
            f"Based on the current allocation process, no modules could be assigned to the following devices due to "
            f"insufficient memory:\n"
            f"{devices_info}\n"
            f"These minimum requirements are specific to this allocation attempt and may vary. Consider increasing "
            f"the available memory for these devices to at least the specified minimum, or adjusting the model config."
        )
    return device_map


def check_device_map(model: nn.Module, device_map: dict[str, Union[int, str, torch.device]]):
    all_module_names = dict(model.named_modules())
    invalid_keys = [k for k in device_map if k != "" and k not in all_module_names]
    if invalid_keys:
        warnings.warn(
            f"The following device_map keys do not match any submodules in the model: {invalid_keys}", UserWarning
        )

    prefixes = tuple(f"{module_name}." for module_name in device_map)
    non_covered = [
        name
        for name in model.state_dict()
        if "" not in device_map and name not in device_map and not name.startswith(prefixes)
    ]
    if non_covered:
        raise ValueError(
            f"The device_map provided does not give any device for the following parameters: {', '.join(non_covered)}"
        )


def load_state_dict(checkpoint_file, device_map=None):
    if not checkpoint_file.endswith(".safetensors"):
        return torch.load(checkpoint_file, map_location=torch.device("cpu"), weights_only=True)

    with safe_open(checkpoint_file, framework="pt") as f:
        metadata = f.metadata()
        weight_names = f.keys()

    if metadata is None:
        logger.warning(
            f"The safetensors archive passed at {checkpoint_file} does not contain metadata. "
            "Make sure to save your model with the `save_pretrained` method. Defaulting to 'pt' metadata."
        )
        metadata = {"format": "pt"}

    if metadata.get("format") not in ["pt", "tf", "flax"]:
        raise OSError(
            f"The safetensors archive passed at {checkpoint_file} does not contain the valid metadata. Make sure "
            "you save your model with the `save_pretrained` method."
        )
    if metadata["format"] != "pt":
        raise ValueError(f"The checkpoint passed was saved with {metadata['format']}, we need a the pt format.")
    if device_map is None:
        return safe_load_file(checkpoint_file)

    # a single device: the file is loaded directly there
    if len(set(device_map.values())) == 1:
        device = list(device_map.values())[0]
        target_device = "cpu" if device == "disk" else normalize_device(device)
        if torch.device(target_device).type == "tpu":
            return {k: v.to(target_device) for k, v in safe_load_file(checkpoint_file).items()}
        return safe_load_file(checkpoint_file, device=target_device)

    devices = list(set(device_map.values()) - {"disk"})
    # the weights of the disk are loaded on the CPU, as are those no entry of the map covers
    if "cpu" not in devices:
        devices.append("cpu")

    device_weights = {device: [] for device in devices}
    for module_name, device in device_map.items():
        if device in devices:
            device_weights[device].extend(
                k for k in weight_names if k == module_name or k.startswith(module_name + ".")
            )
    assigned = {k for names in device_weights.values() for k in names}
    device_weights["cpu"].extend(k for k in weight_names if k not in assigned)

    tensors = {}
    progress_bar = None
    if is_tqdm_available():
        progress_bar = tqdm(
            main_process_only=False,
            total=sum(len(device_weights[device]) for device in devices),
            unit="w",
            smoothing=0,
            leave=False,
        )
    for device in devices:
        target_device = normalize_device(device)
        load_device = "cpu" if torch.device(target_device).type == "tpu" else target_device
        with safe_open(checkpoint_file, framework="pt", device=load_device) as f:
            for key in device_weights[device]:
                if progress_bar is not None:
                    progress_bar.set_postfix(dev=device, refresh=False)
                    progress_bar.set_description(key)
                tensor = f.get_tensor(key)
                if load_device != target_device:
                    tensor = tensor.to(target_device)
                tensors[key] = tensor
                if progress_bar is not None:
                    progress_bar.update()
    if progress_bar is not None:
        progress_bar.close()
    return tensors


def get_state_dict_offloaded_model(model: nn.Module):
    state_dict = {}
    placeholders = set()
    for name, module in model.named_modules():
        if name == "":
            continue
        try:
            with align_module_device(module, "cpu"):
                module_state_dict = module.state_dict()
        except MemoryError:
            raise MemoryError("Offloaded module must fit in CPU memory to call save_model!") from None

        for key, params in module_state_dict.items():
            if params.device == torch.device("meta"):
                placeholders.add(f"{name}.{key}")
            else:
                state_dict[f"{name}.{key}"] = params.to("cpu")

    # a tensor that is on the meta device in one module may have been found in another one
    placeholders -= state_dict.keys()
    if placeholders:
        logger.warning(f"The following tensors were not saved because they were still on meta device: {placeholders}")
    return state_dict


def get_state_dict_from_offload(
    module: nn.Module,
    module_name: str,
    state_dict: dict[str, Union[str, torch.tensor]],
    device_to_put_offload: Union[int, str, torch.device] = "cpu",
):
    root = module_name[: module_name.rfind(".")]
    # a module that is not offloaded stays where it is
    if not has_offloaded_params(module):
        device_to_put_offload = None
    with align_module_device(module, device_to_put_offload):
        for m_key, params in module.state_dict().items():
            if f"{root}.{m_key}" in state_dict:
                state_dict[f"{root}.{m_key}"] = params
    return state_dict


def load_checkpoint_in_model(
    model: nn.Module,
    checkpoint: Union[str, os.PathLike],
    device_map: Optional[dict[str, Union[int, str, torch.device]]] = None,
    offload_folder: Optional[Union[str, os.PathLike]] = None,
    dtype: Optional[Union[str, torch.dtype]] = None,
    offload_state_dict: bool = False,
    offload_buffers: bool = False,
    keep_in_fp32_modules: Optional[list[str]] = None,
    offload_8bit_bnb: bool = False,
    strict: bool = False,
    full_state_dict: bool = True,
    broadcast_from_rank0: bool = False,
):
    if offload_8bit_bnb:
        from .bnb import quantize_and_offload_8bit

    tied_params = find_tied_parameters(model)
    if check_tied_parameters_in_config(model) and len(tied_params) == 0:
        logger.warning(_TIE_WARNING)
    if device_map is not None:
        check_tied_parameters_on_same_device(tied_params, device_map)
        if "disk" in device_map.values():
            if offload_folder is None:
                raise ValueError(
                    "At least one of the model submodule will be offloaded to disk, please pass along an `offload_folder`."
                )
            os.makedirs(offload_folder, exist_ok=True)

    dtype = _get_proper_dtype(dtype)

    checkpoint_files = None
    index_filename = None
    if os.path.isfile(checkpoint):
        if str(checkpoint).endswith(".json"):
            index_filename = checkpoint
        else:
            checkpoint_files = [checkpoint]
    elif os.path.isdir(checkpoint):
        files = os.listdir(checkpoint)
        # a whole state dict, as torch or safetensors file, comes before a sharded checkpoint
        whole = [name for name in (WEIGHTS_NAME, SAFE_WEIGHTS_NAME) if name in files]
        if whole:
            checkpoint_files = [os.path.join(checkpoint, whole[0])]
        else:
            potential_index = [f for f in files if f.endswith(".index.json")]
            if len(potential_index) == 0:
                raise ValueError(
                    f"{checkpoint} is not a folder containing a `.index.json` file or a {WEIGHTS_NAME} or a {SAFE_WEIGHTS_NAME} file"
                )
            if len(potential_index) > 1:
                raise ValueError(
                    f"{checkpoint} containing more than one `.index.json` file, delete the irrelevant ones."
                )
            index_filename = os.path.join(checkpoint, potential_index[0])
    else:
        raise ValueError(
            "`checkpoint` should be the path to a file containing a whole state dict, or the index of a sharded "
            f"checkpoint, or a folder containing a sharded checkpoint or the whole state dict, but got {checkpoint}."
        )

    if index_filename is not None:
        checkpoint_folder = os.path.split(index_filename)[0]
        with open(index_filename) as f:
            index = json.loads(f.read())
        index = index.get("weight_map", index)
        checkpoint_files = [os.path.join(checkpoint_folder, f) for f in sorted(set(index.values()))]

    offload_index = {}
    if offload_state_dict:
        state_dict_folder = tempfile.mkdtemp()
        state_dict_index = {}

    unexpected_keys = set()
    model_keys = set(model.state_dict().keys())
    buffer_names = [name for name, _ in model.named_buffers()]
    model_devices = {t.device for t in model.state_dict().values() if isinstance(t, torch.Tensor)}
    model_physical_devices = model_devices - {torch.device("meta")}
    for checkpoint_file in checkpoint_files:
        if device_map is None:
            # torch >= 2.7 can assign to parameters on the meta device when the others are on one device
            if (is_torch_version(">=", "2.7.0") and len(model_physical_devices) <= 1) or len(model_devices) <= 1:
                from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict

                loaded_checkpoint = (
                    load_state_dict(checkpoint_file, device_map=device_map)
                    if not broadcast_from_rank0 or dist.get_rank() == 0
                    else {}
                )
                set_model_state_dict(
                    model,
                    loaded_checkpoint,
                    options=StateDictOptions(
                        full_state_dict=full_state_dict,
                        strict=strict,
                        broadcast_from_rank0=broadcast_from_rank0,
                    ),
                )
            else:
                loaded_checkpoint = load_state_dict(checkpoint_file, device_map=device_map)
                model.load_state_dict(loaded_checkpoint, strict=strict)
            unexpected_keys.update(set(loaded_checkpoint.keys()) - model_keys)
        else:
            loaded_checkpoint = load_state_dict(checkpoint_file, device_map=device_map)
            for param_name, param in loaded_checkpoint.items():
                # bitsandbytes statistics are set together with their weight
                if "SCB" in param_name:
                    continue

                if param_name not in model_keys:
                    unexpected_keys.add(param_name)
                    if not strict:
                        continue

                module_name = param_name
                while len(module_name) > 0 and module_name not in device_map:
                    module_name = ".".join(module_name.split(".")[:-1])
                if module_name == "" and "" not in device_map:
                    raise ValueError(f"{param_name} doesn't have any device set.")
                param_device = device_map[module_name]
                new_dtype = dtype
                if (
                    dtype == torch.float16
                    and keep_in_fp32_modules is not None
                    and torch.is_floating_point(param)
                    and any(
                        (key in param_name and key + "." in param_name) or key == param_name
                        for key in keep_in_fp32_modules
                    )
                ):
                    new_dtype = torch.float32

                if "weight" in param_name and param_name.replace("weight", "SCB") in loaded_checkpoint.keys():
                    if param.dtype == torch.int8:
                        fp16_statistics = loaded_checkpoint[param_name.replace("weight", "SCB")]
                else:
                    fp16_statistics = None

                if param_device == "disk":
                    if offload_buffers or param_name not in buffer_names:
                        if new_dtype is None:
                            new_dtype = param.dtype
                        if offload_8bit_bnb:
                            quantize_and_offload_8bit(
                                model, param, param_name, new_dtype, offload_folder, offload_index, fp16_statistics
                            )
                            continue
                        set_module_tensor_to_device(model, param_name, "meta", dtype=new_dtype)
                        offload_weight(param, param_name, offload_folder, index=offload_index)
                    else:
                        set_module_tensor_to_device(model, param_name, "cpu", value=param, dtype=new_dtype)
                elif param_device == "cpu" and offload_state_dict:
                    if new_dtype is None:
                        new_dtype = param.dtype
                    if offload_8bit_bnb:
                        quantize_and_offload_8bit(
                            model, param, param_name, new_dtype, state_dict_folder, state_dict_index, fp16_statistics
                        )
                    else:
                        set_module_tensor_to_device(model, param_name, "meta", dtype=new_dtype)
                        offload_weight(param, param_name, state_dict_folder, index=state_dict_index)
                else:
                    set_module_tensor_to_device(
                        model,
                        param_name,
                        param_device,
                        value=param,
                        dtype=new_dtype,
                        fp16_statistics=fp16_statistics,
                    )

        # frees the memory of this shard before the next one is loaded
        del loaded_checkpoint
        gc.collect()

    if not strict and len(unexpected_keys) > 0:
        logger.warning(
            f"Some weights of the model checkpoint at {checkpoint} were not used when"
            f" initializing {model.__class__.__name__}: {unexpected_keys}. This may or may not be an issue - make sure that the checkpoint does not have unnecessary parameters, or that the model definition correctly corresponds to the checkpoint."
        )

    save_offload_index(offload_index, offload_folder)

    if offload_state_dict:
        load_offloaded_weights(model, state_dict_index, state_dict_folder)
        shutil.rmtree(state_dict_folder)

    retie_parameters(model, tied_params)


def get_mixed_precision_context_manager(native_amp=False, autocast_kwargs=None):
    state = AcceleratorState()
    autocast_kwargs = {} if autocast_kwargs is None else autocast_kwargs.to_kwargs()
    if not native_amp:
        return contextlib.nullcontext()
    device_type = (
        "cuda"
        if (state.distributed_type == DistributedType.XLA and is_torch_xla_available(check_is_gpu=True))
        else state.device.type
    )
    if state.mixed_precision == "fp16":
        autocast_kwargs["dtype"] = torch.float16
    elif state.mixed_precision in ["bf16", "fp8"] and state.distributed_type in [
        DistributedType.NO,
        DistributedType.MULTI_CPU,
        DistributedType.MULTI_GPU,
        DistributedType.MULTI_MLU,
        DistributedType.MULTI_SDAA,
        DistributedType.MULTI_MUSA,
        DistributedType.MULTI_SUPA,
        DistributedType.MULTI_NPU,
        DistributedType.MULTI_XPU,
        DistributedType.MULTI_HPU,
        DistributedType.MULTI_NEURON,
        DistributedType.FSDP,
        DistributedType.XLA,
    ]:
        autocast_kwargs["dtype"] = torch.bfloat16
    return torch.autocast(device_type=device_type, **autocast_kwargs)


def get_grad_scaler(distributed_type=None, **kwargs):
    if distributed_type == DistributedType.FSDP:
        from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler

        return ShardedGradScaler(**kwargs)
    if is_torch_xla_available(check_is_gpu=True):
        import torch_xla.amp as xamp

        return xamp.GradScaler(**kwargs)
    device_type, device_module = get_torch_accelerator_backend()
    if device_type == "mps" and not is_torch_version(">=", "2.8.0"):
        raise ValueError("Grad Scaler with MPS device requires a Pytorch >= 2.8.0")
    if device_type in ("mlu", "sdaa", "musa", "npu"):
        return device_module.amp.GradScaler(**kwargs)
    return torch.amp.GradScaler(device_type or "cpu", **kwargs)


def has_offloaded_params(module: torch.nn.Module) -> bool:
    from ..hooks import AlignDevicesHook  # avoid circular import

    return hasattr(module, "_hf_hook") and isinstance(module._hf_hook, AlignDevicesHook) and module._hf_hook.offload


@contextlib.contextmanager
def align_module_device(module: torch.nn.Module, execution_device: Optional[torch.device] = None):
    """Has the parameters of `module` on `execution_device` (the device of its hook when None) inside the context."""
    if has_offloaded_params(module):
        hook = module._hf_hook
        if execution_device is not None:
            original_device = hook.execution_device
            hook.execution_device = execution_device
        try:
            hook.pre_forward(module)
            yield
        finally:
            hook.post_forward(module, None)
            if execution_device is not None:
                hook.execution_device = original_device
    elif execution_device is not None:
        devices = {name: param.device for name, param in module.named_parameters(recurse=False)}
        try:
            for name in devices:
                set_module_tensor_to_device(module, name, execution_device)
            yield
        finally:
            for name, device in devices.items():
                set_module_tensor_to_device(module, name, device)
    else:
        yield
