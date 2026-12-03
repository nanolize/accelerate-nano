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
import pickle
import warnings
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from functools import update_wrapper, wraps
from typing import Any

import torch

from ..state import AcceleratorState, PartialState
from .constants import TORCH_DISTRIBUTED_OPERATION_TYPES
from .dataclasses import DistributedType, TensorInformation
from .imports import is_torch_distributed_available, is_torch_xla_available
from .modeling import normalize_device
from .versions import is_torch_version


if is_torch_xla_available():
    import torch_xla.core.xla_model as xm

if is_torch_distributed_available():
    from torch.distributed import ReduceOp


def is_torch_tensor(tensor):
    return isinstance(tensor, torch.Tensor)


def is_tensor_information(tensor_info):
    return isinstance(tensor_info, TensorInformation)


def is_namedtuple(data):
    return isinstance(data, tuple) and hasattr(data, "_asdict") and hasattr(data, "_fields")


def honor_type(obj, generator):
    if is_namedtuple(obj):
        return type(obj)(*generator)
    return type(obj)(generator)


def recursively_apply(func, data, *args, test_type=is_torch_tensor, error_on_other_type=False, **kwargs):
    def walk(item):
        if isinstance(item, (tuple, list)):
            return honor_type(item, (walk(o) for o in item))
        if isinstance(item, Mapping):
            return type(item)({k: walk(v) for k, v in item.items()})
        if test_type(item):
            return func(item, *args, **kwargs)
        if error_on_other_type:
            raise TypeError(
                f"Unsupported types ({type(item)}) passed to `{func.__name__}`. Only nested list/tuple/dicts of "
                f"objects that are valid for `{test_type.__name__}` should be passed."
            )
        return item

    return walk(data)


def send_to_device(tensor, device, non_blocking=False, skip_keys=None):
    if is_torch_tensor(tensor) or hasattr(tensor, "to"):
        device = normalize_device(device)
        try:
            return tensor.to(device, non_blocking=non_blocking)
        except TypeError:  # `.to` of some objects takes no `non_blocking`
            return tensor.to(device)
    if isinstance(tensor, (tuple, list)):
        return honor_type(tensor, (send_to_device(t, device, non_blocking, skip_keys) for t in tensor))
    if isinstance(tensor, Mapping):
        if isinstance(skip_keys, str):
            skip_keys = [skip_keys]
        skip_keys = skip_keys or []
        return type(tensor)(
            {k: t if k in skip_keys else send_to_device(t, device, non_blocking, skip_keys) for k, t in tensor.items()}
        )
    return tensor


def get_data_structure(data):
    return recursively_apply(lambda t: TensorInformation(shape=t.shape, dtype=t.dtype), data)


def get_shape(data):
    return recursively_apply(lambda t: list(t.shape), data)


def initialize_tensors(data_structure):
    return recursively_apply(
        lambda info: torch.empty(*info.shape, dtype=info.dtype), data_structure, test_type=is_tensor_information
    )


def find_batch_size(data):
    if isinstance(data, (tuple, list, Mapping)):
        if len(data) == 0:
            raise ValueError(f"Cannot find the batch size from empty {type(data)}.")
        return find_batch_size(next(iter(data.values())) if isinstance(data, Mapping) else data[0])
    if not isinstance(data, torch.Tensor):
        raise TypeError(f"Can only find the batch size of tensors but got {type(data)}.")
    return data.shape[0]


def ignorant_find_batch_size(data):
    try:
        return find_batch_size(data)
    except (ValueError, TypeError):
        return None


def listify(data):
    def to_list(tensor):
        tensor = tensor.detach().cpu()
        if tensor.dtype == torch.bfloat16:  # numpy has no bfloat16
            tensor = tensor.to(torch.float32)
        return tensor.tolist()

    return recursively_apply(to_list, data)


def _gatherable(tensor):
    if tensor.ndim == 0:
        tensor = tensor.clone()[None]
    return tensor if tensor.is_contiguous() else tensor.contiguous()


def _tpu_gather(tensor):
    def _tpu_gather_one(tensor):
        return xm.all_gather(_gatherable(tensor))

    res = recursively_apply(_tpu_gather_one, tensor, error_on_other_type=True)
    xm.mark_step()
    return res


def _gpu_gather(tensor):
    state = PartialState()
    gather_op = getattr(torch.distributed, "all_gather_single", None) or torch.distributed.all_gather_into_tensor

    # A workaround for XPU: pending kernels have to finish before the collective call.
    if state.device.type == "xpu" and is_torch_version("<=", "2.8"):
        torch.xpu.synchronize()

    def _gpu_gather_one(tensor):
        tensor = _gatherable(tensor)
        if state.backend is not None and state.backend != "gloo":
            out = torch.empty(state.num_processes * tensor.numel(), dtype=tensor.dtype, device=state.device)
            gather_op(out, tensor)
            return out.view(-1, *tensor.size()[1:])
        # gloo lacks the single-tensor all_gather
        out = [torch.empty_like(tensor) for _ in range(state.num_processes)]
        torch.distributed.all_gather(out, tensor)
        return torch.cat(out, dim=0)

    return recursively_apply(_gpu_gather_one, tensor, error_on_other_type=True)


class DistributedOperationException(Exception):
    pass


def verify_operation(function):
    """Under `ACCELERATE_DEBUG_MODE`, checks device and cross-process shapes of the first argument before the call."""

    @wraps(function)
    def wrapper(*args, **kwargs):
        state = PartialState()
        if state.distributed_type == DistributedType.NO or not state.debug:
            return function(*args, **kwargs)
        operation = f"{function.__module__}.{function.__name__}"
        tensor = kwargs["tensor"] if "tensor" in kwargs else args[0]
        if state.device.type != find_device(tensor).type:
            raise DistributedOperationException(
                f"One or more of the tensors passed to {operation} were not on the {tensor.device.type} while the "
                f"`Accelerator` is configured for {state.device.type}. "
                f"Please move it to the {state.device.type} before calling {operation}."
            )
        output = gather_object([get_shape(tensor)])
        if output[0] is not None and output.count(output[0]) != len(output):
            process_shape_str = "\n  - ".join(f"Process {i}: {shape}" for i, shape in enumerate(output))
            raise DistributedOperationException(
                "Cannot apply desired operation due to shape mismatches. All shapes across devices must be valid."
                f"\n\nOperation: `{operation}`\nInput shapes:\n  - {process_shape_str}"
            )
        return function(*args, **kwargs)

    return wrapper


def chained_operation(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except DistributedOperationException as e:
            operation = f"{function.__module__}.{function.__name__}"
            raise DistributedOperationException(
                f"Error found while calling `{operation}`. Please see the earlier error for more details."
            ) from e

    return wrapper


def _uses_torch_distributed():
    return PartialState().distributed_type in TORCH_DISTRIBUTED_OPERATION_TYPES


@verify_operation
def gather(tensor):
    if PartialState().distributed_type == DistributedType.XLA:
        return _tpu_gather(tensor)
    if _uses_torch_distributed():
        return _gpu_gather(tensor)
    return tensor


def _neuron_padded_size(size):
    # Neuron collectives need static shapes: byte buffers are padded to a power of two of at least 1 MiB.
    padded = 1024 * 1024
    while padded < size:
        padded <<= 1
    return padded


def _neuron_byte_tensor(raw_bytes, padded_size, device):
    tensor = torch.ByteTensor(torch.ByteStorage._from_buffer(raw_bytes)).to(device)
    tensor.resize_(padded_size)
    return tensor


def _neuron_gather_object(object: Any):
    state = PartialState()
    device, n = state.device, state.num_processes
    raw_bytes = pickle.dumps(object)
    sizes = [torch.zeros(1, dtype=torch.long, device=device) for _ in range(n)]
    torch.distributed.all_gather(sizes, torch.tensor([len(raw_bytes)], dtype=torch.long, device=device))
    padded_size = _neuron_padded_size(max(int(s.item()) for s in sizes))

    coalesced = torch.empty(padded_size * n, dtype=torch.uint8, device=device)
    chunks = [coalesced[padded_size * i : padded_size * (i + 1)] for i in range(n)]
    torch.distributed.all_gather(chunks, _neuron_byte_tensor(raw_bytes, padded_size, device))

    result = []
    for size, chunk in zip(sizes, chunks):
        obj = pickle.loads(chunk[: int(size.item())].cpu().numpy().tobytes())
        if isinstance(obj, list):
            result.extend(obj)
        else:
            result.append(obj)
    return result


def gather_object(object: Any):
    state = PartialState()
    if state.distributed_type == DistributedType.XLA:
        raise NotImplementedError("gather objects in TPU is not supported")
    if _uses_torch_distributed():
        if state.device.type == "neuron":
            return _neuron_gather_object(object)
        output_objects = [None] * state.num_processes
        torch.distributed.all_gather_object(output_objects, object)
        return [x for y in output_objects for x in y]
    return object


def _gpu_broadcast_one(tensor, src=0):
    torch.distributed.broadcast(tensor, src=src)
    return tensor


def _tpu_broadcast(tensor, src=0, name="broadcast tensor"):
    if isinstance(tensor, (list, tuple)):
        return honor_type(tensor, (_tpu_broadcast(t, name=f"{name}_{i}") for i, t in enumerate(tensor)))
    if isinstance(tensor, Mapping):
        return type(tensor)({k: _tpu_broadcast(v, name=f"{name}_{k}") for k, v in tensor.items()})
    return xm.mesh_reduce(name, tensor, lambda x: x[src])


TENSOR_TYPE_TO_INT = {
    dtype: i + 1
    for i, dtype in enumerate(
        [
            torch.float,
            torch.double,
            torch.half,
            torch.bfloat16,
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.bool,
        ]
    )
}
TENSOR_INT_TO_DTYPE = {v: k for k, v in TENSOR_TYPE_TO_INT.items()}


def gather_tensor_shape(tensor):
    """Returns (shape tensor, dtype code) of the one non-None `tensor` among the processes."""
    state = PartialState()
    base_tensor = torch.zeros(2**20, dtype=torch.int, device=state.device)
    if tensor is not None:
        metadata = [tensor.ndim, TENSOR_TYPE_TO_INT[tensor.dtype], *tensor.shape]
        base_tensor[: len(metadata)] = torch.tensor(metadata, dtype=torch.int, device=state.device)
    base_tensor = reduce(base_tensor, reduction="sum")
    ndim, dtype = base_tensor[:2].tolist()
    return base_tensor[2 : ndim + 2], dtype


def copy_tensor_to_devices(tensor=None) -> torch.Tensor:
    shape, dtype = gather_tensor_shape(tensor)
    if tensor is None:
        tensor = torch.zeros(tuple(shape.tolist()), dtype=TENSOR_INT_TO_DTYPE[dtype], device=PartialState().device)
    return reduce(tensor, reduction="sum")


@verify_operation
def broadcast(tensor, from_process: int = 0):
    if PartialState().distributed_type == DistributedType.XLA:
        return _tpu_broadcast(tensor, src=from_process, name="accelerate.utils.broadcast")
    if _uses_torch_distributed():
        return recursively_apply(_gpu_broadcast_one, tensor, error_on_other_type=True, src=from_process)
    return tensor


def _neuron_broadcast_object_list(object_list, from_process: int = 0):
    state = PartialState()
    device = state.device
    is_source = state.process_index == from_process
    raw_bytes = pickle.dumps(object_list) if is_source else b""
    size_tensor = torch.tensor([len(raw_bytes)], dtype=torch.long, device=device)
    torch.distributed.all_reduce(size_tensor)
    real_size = int(size_tensor.item())
    padded_size = _neuron_padded_size(real_size)
    if is_source:
        data_tensor = _neuron_byte_tensor(raw_bytes, padded_size, device)
    else:
        data_tensor = torch.zeros(padded_size, dtype=torch.uint8, device=device)
    torch.distributed.broadcast(data_tensor, src=from_process)
    object_list[:] = pickle.loads(data_tensor[:real_size].cpu().numpy().tobytes())[: len(object_list)]
    return object_list


def broadcast_object_list(object_list, from_process: int = 0):
    state = PartialState()
    if state.distributed_type == DistributedType.XLA:
        for i, obj in enumerate(object_list):
            object_list[i] = xm.mesh_reduce("accelerate.utils.broadcast_object_list", obj, lambda x: x[from_process])
    elif _uses_torch_distributed():
        if state.device.type == "neuron":
            _neuron_broadcast_object_list(object_list, from_process=from_process)
        else:
            torch.distributed.broadcast_object_list(object_list, src=from_process)
    return object_list


def slice_tensors(data, tensor_slice, process_index=None, num_processes=None):
    return recursively_apply(lambda t: t[tensor_slice], data)


def concatenate(data, dim=0):
    first = data[0]
    if isinstance(first, (tuple, list)):
        return honor_type(first, (concatenate([d[i] for d in data], dim=dim) for i in range(len(first))))
    if isinstance(first, Mapping):
        return type(first)({k: concatenate([d[k] for d in data], dim=dim) for k in first.keys()})
    if isinstance(first, torch.Tensor):
        return torch.cat(data, dim=dim)
    if isinstance(data, (tuple, list)) and len(data) == 1:
        return first
    raise TypeError(f"Can only concatenate tensors but got {type(first)}")


class CannotPadNestedTensorWarning(UserWarning):
    pass


@chained_operation
def pad_across_processes(tensor, dim=0, pad_index=0, pad_first=False):
    def _pad_across_processes(tensor, dim):
        if getattr(tensor, "is_nested", False):
            warnings.warn(
                "Cannot pad nested tensors without more information. Leaving unprocessed.",
                CannotPadNestedTensorWarning,
            )
            return tensor
        ndim = len(tensor.shape)
        if dim >= ndim or dim < -ndim:
            return tensor
        dim %= ndim
        sizes = gather(torch.tensor(tensor.shape, device=tensor.device)[None]).cpu()
        max_size = max(s[dim] for s in sizes)
        old = tensor.shape[dim]
        if max_size == old:
            return tensor
        new_size = list(tensor.shape)
        new_size[dim] = max_size
        target = [slice(None)] * ndim
        target[dim] = slice(max_size - old, max_size) if pad_first else slice(0, old)
        new_tensor = tensor.new_zeros(tuple(new_size)) + pad_index
        new_tensor[tuple(target)] = tensor
        return new_tensor

    return recursively_apply(_pad_across_processes, tensor, dim, error_on_other_type=True)


def pad_input_tensors(tensor, batch_size, num_processes, dim=0):
    per_process = batch_size // num_processes
    last_inputs = batch_size - per_process * num_processes
    to_pad = num_processes - (per_process or batch_size)
    if last_inputs > to_pad < 1:
        to_pad = last_inputs - to_pad

    def _pad_input_tensors(tensor):
        new_size = list(tensor.shape)
        new_size[0] = batch_size + to_pad
        target = [slice(None)] * len(new_size)
        target[dim] = slice(0, tensor.shape[dim])
        new_tensor = tensor.new_zeros(tuple(new_size))
        new_tensor[tuple(target)] = tensor
        return new_tensor

    return recursively_apply(_pad_input_tensors, tensor, error_on_other_type=True)


@verify_operation
def reduce(tensor, reduction="mean", scale=1.0):
    state = PartialState()

    def _reduce_across_processes(tensor):
        cloned_tensor = tensor.clone()
        if state.distributed_type == DistributedType.NO:
            return cloned_tensor
        if state.distributed_type == DistributedType.XLA:
            # mark_step forces the pending graph to run so that the reduced values are not stale
            xm.mark_step()
            xm.all_reduce(xm.REDUCE_MAX if reduction == "max" else xm.REDUCE_SUM, [cloned_tensor], scale)
            xm.mark_step()
        elif state.distributed_type.value in TORCH_DISTRIBUTED_OPERATION_TYPES:
            torch.distributed.all_reduce(cloned_tensor, ReduceOp.MAX if reduction == "max" else ReduceOp.SUM)
        if reduction == "mean":
            cloned_tensor /= state.num_processes
        return cloned_tensor

    return recursively_apply(_reduce_across_processes, tensor, error_on_other_type=True)


def _is_fp16_bf16_tensor(tensor):
    return is_torch_tensor(tensor) and tensor.dtype in (torch.float16, torch.bfloat16)


def convert_to_fp32(tensor):
    return recursively_apply(torch.Tensor.float, tensor, test_type=_is_fp16_bf16_tensor)


class ConvertOutputsToFp32:
    def __init__(self, model_forward):
        self.model_forward = model_forward
        update_wrapper(self, model_forward)

    def __call__(self, *args, **kwargs):
        return convert_to_fp32(self.model_forward(*args, **kwargs))

    def __getstate__(self):
        raise pickle.PicklingError(
            "Cannot pickle a prepared model with automatic mixed precision, please unwrap the model with `Accelerator.unwrap_model(model)` before pickling it."
        )


def convert_outputs_to_fp32(model_forward):
    model_forward = ConvertOutputsToFp32(model_forward)

    # A plain function, so that it can be bound as a method of the model.
    def forward(*args, **kwargs):
        return model_forward(*args, **kwargs)

    forward.__wrapped__ = model_forward
    return forward


def find_device(data):
    if isinstance(data, torch.Tensor):
        return data.device
    if isinstance(data, Mapping):
        data = data.values()
    elif not isinstance(data, (tuple, list)):
        return None
    for obj in data:
        device = find_device(obj)
        if device is not None:
            return device


@contextmanager
def GatheredParameters(params, modifier_rank=None, fwd_module=None, enabled=True):
    state = AcceleratorState()
    if state.distributed_type != DistributedType.DEEPSPEED or (
        state.deepspeed_plugin is not None and not state.deepspeed_plugin.is_zero3_init_enabled()
    ):
        context = nullcontext()
    else:
        import deepspeed

        context = deepspeed.zero.GatheredParameters(
            params, modifier_rank=modifier_rank, fwd_module=fwd_module, enabled=enabled
        )
    with context:
        yield
