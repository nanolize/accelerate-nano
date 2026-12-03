import platform
import re
import socket
from codecs import encode
from collections import OrderedDict
from copy import copy
from functools import partial, reduce
from types import MethodType
from typing import Optional

import numpy as np
import torch
from packaging.version import Version
from safetensors.torch import save_file as safe_save_file

from ..commands.config.default import write_basic_config  # noqa: F401
from ..logging import get_logger
from ..state import PartialState
from .dataclasses import DistributedType
from .imports import (
    is_deepspeed_available,
    is_numpy_available,
    is_torch_distributed_available,
    is_torch_xla_available,
)
from .modeling import id_tensor_storage
from .transformer_engine import convert_model


logger = get_logger(__name__)

if is_torch_xla_available():
    import torch_xla.core.xla_model as xm


def is_compiled_module(module: torch.nn.Module) -> bool:
    return isinstance(module, torch._dynamo.eval_frame.OptimizedModule)


def has_compiled_regions(module: torch.nn.Module) -> bool:
    if not module._modules:
        return False
    optimized = torch._dynamo.eval_frame.OptimizedModule
    return any(isinstance(m, optimized) for m in module.modules())


def is_repeated_blocks(module: torch.nn.Module) -> bool:
    return (
        isinstance(module, torch.nn.ModuleList)
        and len(module) > 0
        and all(isinstance(m, type(module[0])) for m in module)
    )


def has_repeated_blocks(module: torch.nn.Module) -> bool:
    return bool(module._modules) and any(is_repeated_blocks(m) for m in module.modules())


def _rebind(value, old, new):
    # A shallow module copy still holds bound methods and partials (hook forwards) of the module it was copied from.
    if isinstance(value, MethodType) and value.__self__ is old:
        return MethodType(value.__func__, new)
    if isinstance(value, partial):

        def swap(arg):
            return new if arg is old else arg

        rebound = partial(
            _rebind(value.func, old, new), *map(swap, value.args), **{k: swap(v) for k, v in value.keywords.items()}
        )
        rebound.__dict__.update(value.__dict__)
        if hasattr(value, "__wrapped__"):
            rebound.__wrapped__ = _rebind(value.__wrapped__, old, new)
        return rebound
    return value


def _rebind_all(old, new):
    for name, value in list(new.__dict__.items()):
        new.__dict__[name] = _rebind(value, old, new)


def _compile_copy(module, compile_kwargs):
    if is_repeated_blocks(module):
        new_module = torch.nn.ModuleList()
        for block in module:
            new_block = copy(block)
            _rebind_all(block, new_block)
            new_block.compile(**compile_kwargs)
            new_module.append(torch.compile(new_block, **compile_kwargs))
        return new_module
    if not has_repeated_blocks(module):
        return torch.compile(module, **compile_kwargs)
    new_module = type(module).__new__(type(module))
    new_module.__dict__.update(module.__dict__)
    _rebind_all(module, new_module)
    new_module._modules = {}
    for name, child in module.named_children():
        new_module.add_module(name, _compile_copy(child, compile_kwargs))
    return new_module


def compile_regions(module: torch.nn.Module, **compile_kwargs) -> torch.nn.Module:
    """Returns a copy whose repeated blocks (same-class `ModuleList`s) and remaining parts are compiled separately."""
    new_module = _compile_copy(module, compile_kwargs)
    # Kept so that `extract_model_from_parallel` can give the uncompiled model back.
    new_module.__dict__.setdefault("_orig_mod", module)
    return new_module


def _compile_in_place(module, compile_kwargs):
    if is_repeated_blocks(module):
        for block in module:
            block.compile(**compile_kwargs)
    elif has_repeated_blocks(module):
        for child in module.children():
            _compile_in_place(child, compile_kwargs)
    else:
        module.compile(**compile_kwargs)


def compile_regions_deepspeed(module: torch.nn.Module, **compile_kwargs):
    _compile_in_place(module, compile_kwargs)


def compile_regions_fsdp2(module: torch.nn.Module, **compile_kwargs) -> torch.nn.Module:
    """In-place `module.compile()` keeps `_call_impl` on the call path, so hooks `fully_shard` adds later still run."""
    _compile_in_place(module, compile_kwargs)
    return module


def model_has_dtensor(model: torch.nn.Module) -> bool:
    if not is_torch_distributed_available():
        return False
    from torch.distributed.tensor import DTensor

    return any(isinstance(p, DTensor) for p in model.parameters())


def get_model_tp_size(model: torch.nn.Module) -> Optional[int]:
    # transformers<5 keeps it on the model, transformers>=5 in `config.distributed_config`.
    tp_size = getattr(model, "tp_size", None)
    if tp_size is not None:
        return tp_size
    config = getattr(getattr(model, "config", None), "distributed_config", None)
    return config.get("tp_size") if isinstance(config, dict) else getattr(config, "tp_size", None)


def _unwrap_recursively(module):
    while hasattr(module, "module"):
        module = module.module
    for name, child in module.named_children():
        setattr(module, name, _unwrap_recursively(child))
    return module


def extract_model_from_parallel(
    model, keep_fp32_wrapper: bool = True, keep_torch_compile: bool = True, recursive: bool = False
):
    options = (torch.nn.parallel.DistributedDataParallel, torch.nn.DataParallel)
    if is_deepspeed_available():
        from deepspeed import DeepSpeedEngine

        options += (DeepSpeedEngine,)
    if is_torch_distributed_available():
        from torch.distributed.fsdp.fully_sharded_data_parallel import FullyShardedDataParallel

        options += (FullyShardedDataParallel,)

    # `_orig_mod` is an attribute of a fully compiled model and a `__dict__` entry after `compile_regions`.
    is_compiled = is_compiled_module(model)
    compiled_model = None
    if is_compiled:
        compiled_model, model = model, model._orig_mod
    elif has_compiled_regions(model) and "_orig_mod" in model.__dict__:
        compiled_model, model = model, model.__dict__["_orig_mod"]

    while isinstance(model, options):
        model = model.module
    if recursive:
        model = _unwrap_recursively(model)

    if not keep_fp32_wrapper:
        forward = model.forward
        original_forward = model.__dict__.pop("_original_forward", None)
        if original_forward is not None:
            while hasattr(forward, "__wrapped__"):
                forward = forward.__wrapped__
                if forward == original_forward:
                    break
            # `_original_forward` is already bound to the model; an unwrapped function is not.
            model.forward = original_forward if forward == original_forward else MethodType(forward, model)
        if getattr(model, "_converted_to_transformer_engine", False):
            convert_model(model, to_transformer_engine=False)

    if keep_torch_compile and compiled_model is not None:
        if is_compiled:
            compiled_model._orig_mod = model
        else:
            compiled_model.__dict__["_orig_mod"] = model
        model = compiled_model
    return model


def wait_for_everyone():
    PartialState().wait_for_everyone()


def clean_state_dict_for_safetensors(state_dict: dict):
    """Drops, in place, every name but the first of tensors sharing memory and returns a contiguous copy."""
    seen, removed = set(), set()
    for name, tensor in list(state_dict.items()):
        if isinstance(tensor, str):  # bnb serialization
            continue
        ptr = id_tensor_storage(tensor)
        if ptr in seen:
            removed.add(name)
            del state_dict[name]
        seen.add(ptr)
    if removed:
        logger.warning(
            f"Removed shared tensor {removed} while saving. This should be OK, but check by verifying that you don't receive any warning while reloading",
        )
    return {k: v.contiguous() if isinstance(v, torch.Tensor) else v for k, v in state_dict.items()}


def save(obj, f, save_on_each_node: bool = False, safe_serialization: bool = False):
    state = PartialState()
    # XLA tensors all share one storage id, so they must be on CPU before aliases are removed.
    if state.distributed_type == DistributedType.XLA:
        obj = xm._maybe_convert_to_cpu(obj)
    if safe_serialization:
        save_func = partial(safe_save_file, metadata={"format": "pt"})
        if isinstance(obj, OrderedDict):
            obj = clean_state_dict_for_safetensors(obj)
    else:
        save_func = torch.save
    if state.is_local_main_process if save_on_each_node else state.is_main_process:
        save_func(obj, f)


# What `load` lets `weights_only=True` unpickle: numpy arrays and the RNG states.
TORCH_SAFE_GLOBALS = [
    (np._core if is_numpy_available("2.0.0") else np.core).multiarray._reconstruct,
    np.ndarray,
    encode,
    np.dtype,
]
if is_numpy_available("1.25.0"):
    TORCH_SAFE_GLOBALS.append(np.dtypes.UInt32DType)


def load(f, map_location=None, **kwargs):
    """`torch.load` with `weights_only=True` by default; the safe globals are restored afterwards."""
    try:
        old_safe_globals = torch.serialization.get_safe_globals()
        kwargs.setdefault("weights_only", True)
        torch.serialization.add_safe_globals(TORCH_SAFE_GLOBALS)
        return torch.load(f, map_location=map_location, **kwargs)
    finally:
        torch.serialization.clear_safe_globals()
        if old_safe_globals:
            torch.serialization.add_safe_globals(old_safe_globals)


def get_pretty_name(obj):
    if not hasattr(obj, "__qualname__") and not hasattr(obj, "__name__"):
        obj = getattr(obj, "__class__", obj)
    for attr in ("__qualname__", "__name__"):
        if hasattr(obj, attr):
            return getattr(obj, attr)
    return str(obj)


def merge_dicts(source, destination):
    for key, value in source.items():
        if isinstance(value, dict):
            merge_dicts(value, destination.setdefault(key, {}))
        else:
            destination[key] = value
    return destination


def is_port_in_use(port: Optional[int] = None) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("localhost", 29500 if port is None else port)) == 0


def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def convert_bytes(size):
    for unit in ("bytes", "KB", "MB", "GB", "TB"):
        if size < 1024.0:
            return f"{round(size, 2)} {unit}"
        size /= 1024.0
    return f"{round(size, 2)} PB"


def check_os_kernel():
    info = platform.uname()
    if info.system != "Linux":
        return
    match = re.search(r"(\d+\.\d+\.\d+)", info.release)
    if match is None:
        return
    version, min_version = match.group(), "5.5.0"
    if Version(version) < Version(min_version):
        logger.warning(
            f"Detected kernel version {version}, which is below the recommended minimum of {min_version}; this can "
            "cause the process to hang. It is recommended to upgrade the kernel to the minimum version or higher.",
            main_process_only=True,
        )


def recursive_getattr(obj, attr: str):
    return reduce(getattr, attr.split("."), obj)


def get_module_children_bottom_up(model: torch.nn.Module, return_fqns: bool = False) -> list[torch.nn.Module]:
    """Modules of `model` (or `(qualified name, module)` pairs), children before parents, `model` itself last."""
    stack, ordered = [("", model)], []
    while stack:
        name, module = stack.pop()
        stack.extend((f"{name}.{child_name}" if name else child_name, child) for child_name, child in module.named_children())
        ordered.append((name, module) if return_fqns else module)
    return ordered[::-1]
