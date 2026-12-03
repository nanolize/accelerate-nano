import functools
from collections.abc import Mapping
from typing import Optional, Union

import torch
import torch.nn as nn

from .state import PartialState
from .utils import (
    PrefixedDataset,
    find_device,
    named_module_tensors,
    normalize_device,
    send_to_device,
    set_module_tensor_to_device,
)
from .utils.memory import clear_device_cache
from .utils.modeling import get_non_persistent_buffers
from .utils.other import recursive_getattr


def _compiler_disable(fn):
    # `torch.compiler.disable` imports `torch._dynamo` (seconds), so it is applied at the first call only.
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if not hasattr(wrapper, "_compiled_fn"):
            wrapper._compiled_fn = torch.compiler.disable(fn)
        return wrapper._compiled_fn(*args, **kwargs)

    return wrapper


class ModelHook:
    """Callbacks around a module's forward; `no_grad = True` runs the forward under `torch.no_grad()`."""

    no_grad = False

    def init_hook(self, module):
        return module

    def pre_forward(self, module, *args, **kwargs):
        return args, kwargs

    def post_forward(self, module, output):
        return output

    def detach_hook(self, module):
        return module


class SequentialHook(ModelHook):
    def __init__(self, *hooks):
        self.hooks = hooks

    def init_hook(self, module):
        for hook in self.hooks:
            module = hook.init_hook(module)
        return module

    @_compiler_disable
    def pre_forward(self, module, *args, **kwargs):
        for hook in self.hooks:
            args, kwargs = hook.pre_forward(module, *args, **kwargs)
        return args, kwargs

    @_compiler_disable
    def post_forward(self, module, output):
        for hook in self.hooks:
            output = hook.post_forward(module, output)
        return output

    def detach_hook(self, module):
        for hook in self.hooks:
            module = hook.detach_hook(module)
        return module


def _hooked_forward(module, *args, **kwargs):
    hook = module._hf_hook
    args, kwargs = hook.pre_forward(module, *args, **kwargs)
    if hook.no_grad:
        with torch.no_grad():
            output = module._old_forward(*args, **kwargs)
    else:
        output = module._old_forward(*args, **kwargs)
    return hook.post_forward(module, output)


def _forward_owner(module):
    # A forward set on a GraphModuleImpl instance would freeze it against later changes of the graph.
    return type(module) if "GraphModuleImpl" in str(type(module)) else module


def add_hook_to_module(module: nn.Module, hook: ModelHook, append: bool = False):
    """Replaces the module's hook, or chains the new one after it with `append=True`."""
    if append and getattr(module, "_hf_hook", None) is not None:
        old_hook = module._hf_hook
        remove_hook_from_module(module)
        hook = SequentialHook(old_hook, hook)

    if not (hasattr(module, "_hf_hook") and hasattr(module, "_old_forward")):
        module._old_forward = module.forward
    old_forward = module._old_forward
    module = hook.init_hook(module)
    module._hf_hook = hook
    _forward_owner(module).forward = functools.update_wrapper(functools.partial(_hooked_forward, module), old_forward)
    return module


def remove_hook_from_module(module: nn.Module, recurse=False):
    if hasattr(module, "_hf_hook"):
        module._hf_hook.detach_hook(module)
        del module._hf_hook
    if hasattr(module, "_old_forward"):
        _forward_owner(module).forward = module._old_forward
        del module._old_forward
    # The warning wrappers `dispatch_model` puts on `to`, `cuda`, ...
    for name in [k for k, v in module.__dict__.items() if getattr(v, "_accelerate_added_attribute", False)]:
        module.__dict__.pop(name, None)
    if recurse:
        for child in module.children():
            remove_hook_from_module(child, recurse)
    return module


def remove_hook_from_submodules(module: nn.Module):
    remove_hook_from_module(module, recurse=True)


class AlignDevicesHook(ModelHook):
    """
    With `offload`, weights stay on the meta device and are loaded from `weights_map` for each forward.
    `tied_params_map` maps a data pointer to that tensor's copy on each device, so tied weights load once.
    """

    def __init__(
        self,
        execution_device: Optional[Union[int, str, torch.device]] = None,
        offload: bool = False,
        io_same_device: bool = False,
        weights_map: Optional[Mapping] = None,
        offload_buffers: bool = False,
        place_submodules: bool = False,
        skip_keys: Optional[Union[str, list[str]]] = None,
        tied_params_map: Optional[dict[int, dict[torch.device, torch.Tensor]]] = None,
    ):
        self.execution_device = execution_device
        self.offload = offload
        self.io_same_device = io_same_device
        self.weights_map = weights_map
        self.offload_buffers = offload_buffers
        self.place_submodules = place_submodules
        self.skip_keys = skip_keys
        self.input_device = None
        self.tied_params_names = set()
        self.tied_params_map = tied_params_map

    def __repr__(self):
        return (
            f"AlignDevicesHook(execution_device={self.execution_device}, offload={self.offload}, "
            f"io_same_device={self.io_same_device}, offload_buffers={self.offload_buffers}, "
            f"place_submodules={self.place_submodules}, skip_keys={repr(self.skip_keys)})"
        )

    def _offloaded_names(self, module):
        return [
            name
            for name, _ in named_module_tensors(
                module, include_buffers=self.offload_buffers, recurse=self.place_submodules, remove_non_persistent=True
            )
        ]

    def _place(self, module, names):
        for name in names:
            set_module_tensor_to_device(module, name, self.execution_device, tied_params_map=self.tied_params_map)

    def init_hook(self, module):
        # data_ptr() is always zero on the meta device, so tied weights cannot be tracked there.
        if self.execution_device == "meta" or self.execution_device == torch.device("meta"):
            self.tied_params_map = None

        if not self.offload:
            if self.execution_device is not None:
                self._place(module, [n for n, _ in named_module_tensors(module, recurse=self.place_submodules)])
            return module

        self.original_devices = {
            name: param.device for name, param in named_module_tensors(module, recurse=self.place_submodules)
        }
        if self.weights_map is None:
            self.weights_map = {
                name: param.to("cpu")
                for name, param in named_module_tensors(
                    module, include_buffers=self.offload_buffers, recurse=self.place_submodules
                )
            }
        for name in self._offloaded_names(module):
            # A disk-offloaded weight has no stable pointer, so tied weights are remembered by name and their
            # pointers are added to `tied_params_map` when they are loaded.
            if self.tied_params_map is not None and recursive_getattr(module, name).data_ptr() in self.tied_params_map:
                self.tied_params_names.add(name)
            set_module_tensor_to_device(module, name, "meta")
        if self.execution_device is not None:
            if self.offload_buffers:
                self._place(module, get_non_persistent_buffers(module, recurse=self.place_submodules))
            else:
                self._place(module, [n for n, _ in module.named_buffers(recurse=self.place_submodules)])
        return module

    def _maybe_get_fp16_statistics(self, name, value):
        # bitsandbytes int8 weights keep their scale statistics as a separate `SCB` entry of the state dict.
        if value is None or value.dtype != torch.int8 or "weight" not in name:
            return None
        statistics_name = name.replace("weight", "SCB")
        return self.weights_map[statistics_name] if statistics_name in self.weights_map else None

    @_compiler_disable
    def _onload_weights(self, module):
        self.tied_pointers_to_remove = set()
        device = normalize_device(self.execution_device)
        tied = self.tied_params_map
        for name in self._offloaded_names(module):
            value = self.weights_map[name]
            if name in self.tied_params_names and value.data_ptr() not in tied:
                tied[value.data_ptr()] = {}
            # Copies this forward loads are removed from the map afterwards, so that their memory can be freed.
            if (
                value is not None
                and tied is not None
                and value.data_ptr() in tied
                and device not in tied[value.data_ptr()]
            ):
                self.tied_pointers_to_remove.add((value.data_ptr(), device))
            set_module_tensor_to_device(
                module,
                name,
                device,
                value=value,
                fp16_statistics=self._maybe_get_fp16_statistics(name, value),
                tied_params_map=tied,
            )

    @_compiler_disable
    def _offload_weights(self, module):
        for name in self._offloaded_names(module):
            set_module_tensor_to_device(module, name, "meta")
            if type(module).__name__ == "Linear8bitLt":
                module.state.CB = module.state.SCB = module.state.CxB = None
        for pointer, device in self.tied_pointers_to_remove:
            self.tied_params_map[pointer].pop(device, None)
        self.tied_pointers_to_remove = set()

    def pre_forward(self, module, *args, **kwargs):
        if self.io_same_device:
            self.input_device = find_device([args, kwargs])
        if self.offload:
            self._onload_weights(module)
        return send_to_device(args, self.execution_device), send_to_device(
            kwargs, self.execution_device, skip_keys=self.skip_keys
        )

    def post_forward(self, module, output):
        if self.offload:
            self._offload_weights(module)
        if self.io_same_device and self.input_device is not None:
            output = send_to_device(output, self.input_device, skip_keys=self.skip_keys)
        return output

    def detach_hook(self, module):
        if self.offload:
            for name, device in self.original_devices.items():
                if device != torch.device("meta"):
                    value = self.weights_map.get(name, None)
                    fp16_statistics = self._maybe_get_fp16_statistics(name, value)
                    set_module_tensor_to_device(module, name, device, value=value, fp16_statistics=fp16_statistics)
        return module


def _child_name(module_name, child_name):
    return f"{module_name}.{child_name}" if module_name else child_name


def attach_execution_device_hook(
    module, execution_device, skip_keys=None, preload_module_classes=None, tied_params_map=None
):
    """Gives every submodule that has weights and no hook yet a hook sending its inputs to `execution_device`."""
    if not hasattr(module, "_hf_hook") and len(module.state_dict()) > 0:
        add_hook_to_module(
            module, AlignDevicesHook(execution_device, skip_keys=skip_keys, tied_params_map=tied_params_map)
        )
    if preload_module_classes is not None and type(module).__name__ in preload_module_classes:
        return
    for child in module.children():
        attach_execution_device_hook(
            child,
            execution_device,
            skip_keys=skip_keys,
            preload_module_classes=preload_module_classes,
            tied_params_map=tied_params_map,
        )


def attach_align_device_hook(
    module: torch.nn.Module,
    execution_device: Optional[torch.device] = None,
    offload: bool = False,
    weights_map: Optional[Mapping] = None,
    offload_buffers: bool = False,
    module_name: str = "",
    skip_keys: Optional[Union[str, list[str]]] = None,
    preload_module_classes: Optional[list[str]] = None,
    tied_params_map: Optional[dict[int, dict[torch.device, torch.Tensor]]] = None,
):
    """A module whose class is in `preload_module_classes` is offloaded as a whole, with its submodules."""
    full_offload = offload and preload_module_classes is not None and type(module).__name__ in preload_module_classes
    if full_offload or any(True for _ in named_module_tensors(module)):
        hook = AlignDevicesHook(
            execution_device=execution_device,
            offload=offload,
            weights_map=None if weights_map is None else PrefixedDataset(weights_map, _child_name(module_name, "")),
            offload_buffers=offload_buffers,
            place_submodules=full_offload,
            skip_keys=skip_keys,
            tied_params_map=tied_params_map,
        )
        add_hook_to_module(module, hook, append=True)
    if full_offload:
        return
    for child_name, child in module.named_children():
        attach_align_device_hook(
            child,
            execution_device=execution_device,
            offload=offload,
            weights_map=weights_map,
            offload_buffers=offload_buffers,
            module_name=_child_name(module_name, child_name),
            preload_module_classes=preload_module_classes,
            skip_keys=skip_keys,
            tied_params_map=tied_params_map,
        )


def attach_align_device_hook_on_blocks(
    module: nn.Module,
    execution_device=None,
    offload=False,
    weights_map: Optional[Mapping] = None,
    offload_buffers: bool = False,
    module_name: str = "",
    skip_keys=None,
    preload_module_classes=None,
    tied_params_map=None,
):
    """`execution_device` and `offload` may be given per module name; a module named there is hooked as one block."""
    common = {"skip_keys": skip_keys, "tied_params_map": tied_params_map}
    offloading = {
        "offload": True,
        "weights_map": weights_map,
        "offload_buffers": offload_buffers,
        "module_name": module_name,
        **common,
    }
    if not isinstance(execution_device, Mapping) and not isinstance(offload, dict):
        if offload:
            attach_align_device_hook(module, execution_device=execution_device, **offloading)
        else:
            add_hook_to_module(
                module, AlignDevicesHook(execution_device, io_same_device=True, place_submodules=True, **common)
            )
        return

    if not isinstance(execution_device, Mapping):
        execution_device = dict.fromkeys(offload, execution_device)
    if not isinstance(offload, Mapping):
        offload = dict.fromkeys(execution_device, offload)

    is_root = module_name == ""
    if module_name in execution_device and module_name in offload:
        device = execution_device[module_name]
        if not offload[module_name]:
            hook = AlignDevicesHook(
                device, offload_buffers=offload_buffers, io_same_device=is_root, place_submodules=True, **common
            )
            add_hook_to_module(module, hook)
            attach_execution_device_hook(module, device, **common)
        else:
            attach_align_device_hook(
                module, execution_device=device, preload_module_classes=preload_module_classes, **offloading
            )
            if not hasattr(module, "_hf_hook"):
                add_hook_to_module(module, AlignDevicesHook(device, io_same_device=is_root, **common))
            attach_execution_device_hook(module, device, preload_module_classes=preload_module_classes, **common)
    elif is_root:
        add_hook_to_module(module, AlignDevicesHook(execution_device.get(""), io_same_device=True, **common))

    for child_name, child in module.named_children():
        attach_align_device_hook_on_blocks(
            child,
            execution_device=execution_device,
            offload=offload,
            weights_map=weights_map,
            offload_buffers=offload_buffers,
            module_name=_child_name(module_name, child_name),
            preload_module_classes=preload_module_classes,
            **common,
        )


class CpuOffload(ModelHook):
    """Keeps the module on CPU until its forward, and then offloads the model of `prev_module_hook`."""

    def __init__(
        self,
        execution_device: Optional[Union[str, int, torch.device]] = None,
        prev_module_hook: Optional["UserCpuOffloadHook"] = None,
    ):
        self.prev_module_hook = prev_module_hook
        self.execution_device = execution_device if execution_device is not None else PartialState().default_device

    def init_hook(self, module):
        return module.to("cpu")

    @_compiler_disable
    def pre_forward(self, module, *args, **kwargs):
        prev = self.prev_module_hook
        if isinstance(prev, UserCpuOffloadHook) and next(prev.model.parameters()).device != torch.device("cpu"):
            prev.offload()
            clear_device_cache()
        if next(module.parameters()).device == self.execution_device:
            return args, kwargs
        module.to(self.execution_device)
        return send_to_device(args, self.execution_device), send_to_device(kwargs, self.execution_device)


class UserCpuOffloadHook:
    def __init__(self, model, hook):
        self.model = model
        self.hook = hook

    def offload(self):
        self.hook.init_hook(self.model)

    def remove(self):
        remove_hook_from_module(self.model)


class LayerwiseCastingHook(ModelHook):
    """Stores the module's weights in `storage_dtype` and casts them to `compute_dtype` for each forward."""

    _is_stateful = False

    def __init__(self, storage_dtype: torch.dtype, compute_dtype: torch.dtype, non_blocking: bool) -> None:
        self.storage_dtype = storage_dtype
        self.compute_dtype = compute_dtype
        self.non_blocking = non_blocking

    def init_hook(self, module: torch.nn.Module):
        module.to(dtype=self.storage_dtype, non_blocking=self.non_blocking)
        return module

    @_compiler_disable
    def pre_forward(self, module: torch.nn.Module, *args, **kwargs):
        module.to(dtype=self.compute_dtype, non_blocking=self.non_blocking)
        return args, kwargs

    @_compiler_disable
    def post_forward(self, module: torch.nn.Module, output):
        module.to(dtype=self.storage_dtype, non_blocking=self.non_blocking)
        return output
