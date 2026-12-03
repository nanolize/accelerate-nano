import logging
import os
import re
from contextlib import contextmanager
from functools import wraps
from typing import Optional, Union

import torch
import torch.nn as nn

from .hooks import (
    AlignDevicesHook,
    CpuOffload,
    LayerwiseCastingHook,
    UserCpuOffloadHook,
    add_hook_to_module,
    attach_align_device_hook,
    attach_align_device_hook_on_blocks,
)
from .utils import (
    OffloadedWeightsLoader,
    check_cuda_p2p_ib_support,
    check_device_map,
    extract_submodules_state_dict,
    find_tied_parameters,
    get_balanced_memory,
    get_torch_accelerator_backend,
    infer_auto_device_map,
    is_bnb_available,
    load_checkpoint_in_model,
    normalize_device,
    offload_state_dict,
    parse_flag_from_env,
    retie_parameters,
)
from .utils.constants import SUPPORTED_PYTORCH_LAYERS_FOR_UPCASTING
from .utils.other import recursive_getattr


logger = logging.getLogger(__name__)


@contextmanager
def init_empty_weights(include_buffers: Optional[bool] = None):
    with init_on_device(torch.device("meta"), include_buffers=include_buffers) as f:
        yield f


@contextmanager
def init_on_device(device: torch.device, include_buffers: Optional[bool] = None):
    """`include_buffers` defaults to the flag `ACCELERATE_INIT_INCLUDE_BUFFERS`; without it only parameters move."""
    if include_buffers is None:
        include_buffers = parse_flag_from_env("ACCELERATE_INIT_INCLUDE_BUFFERS", False)
    if include_buffers:
        with device:
            yield
        return

    register_parameter = nn.Module.register_parameter

    def register_parameter_on_device(module, name, param):
        register_parameter(module, name, param)
        if param is not None:
            registered = module._parameters[name]
            attributes = registered.__dict__
            attributes["requires_grad"] = param.requires_grad
            # Not an argument of the parameter's constructor.
            is_hf_initialized = attributes.pop("_is_hf_initialized", None)
            module._parameters[name] = type(registered)(registered.to(device), **attributes)
            if is_hf_initialized is not None:
                module._parameters[name]._is_hf_initialized = is_hf_initialized

    try:
        nn.Module.register_parameter = register_parameter_on_device
        yield
    finally:
        nn.Module.register_parameter = register_parameter


def _offload(model, execution_device, offload_buffers, weights_map, preload_module_classes):
    if execution_device is None:
        execution_device = next(iter(model.parameters())).device
    add_hook_to_module(model, AlignDevicesHook(io_same_device=True), append=True)
    attach_align_device_hook(
        model,
        execution_device=execution_device,
        offload=True,
        offload_buffers=offload_buffers,
        weights_map=weights_map,
        preload_module_classes=preload_module_classes,
    )
    return model


def cpu_offload(
    model: nn.Module,
    execution_device: Optional[torch.device] = None,
    offload_buffers: bool = False,
    state_dict: Optional[dict[str, torch.Tensor]] = None,
    preload_module_classes: Optional[list[str]] = None,
):
    if state_dict is None:
        state_dict = {n: p.to("cpu") for n, p in model.state_dict().items()}
    return _offload(model, execution_device, offload_buffers, state_dict, preload_module_classes)


def cpu_offload_with_hook(
    model: torch.nn.Module,
    execution_device: Optional[Union[int, str, torch.device]] = None,
    prev_module_hook: Optional[UserCpuOffloadHook] = None,
):
    hook = CpuOffload(execution_device=execution_device, prev_module_hook=prev_module_hook)
    add_hook_to_module(model, hook, append=True)
    return model, UserCpuOffloadHook(model, hook)


def _has_offload_index(folder):
    return os.path.isdir(folder) and os.path.isfile(os.path.join(folder, "index.json"))


def disk_offload(
    model: nn.Module,
    offload_dir: Union[str, os.PathLike],
    execution_device: Optional[torch.device] = None,
    offload_buffers: bool = False,
    preload_module_classes: Optional[list[str]] = None,
):
    if not _has_offload_index(offload_dir):
        offload_state_dict(offload_dir, model.state_dict())
    weights_map = OffloadedWeightsLoader(save_folder=offload_dir)
    return _offload(model, execution_device, offload_buffers, weights_map, preload_module_classes)


def _warn_on_move(fn, model):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if fn.__name__ != "to" or torch._C._nn._parse_to(*args, **kwargs)[0] is not None:
            logger.warning("You shouldn't move a model that is dispatched using accelerate hooks.")
        if any(param.device == torch.device("meta") for param in model.parameters()):
            raise RuntimeError("You can't move a model that has some modules offloaded to cpu or disk.")
        return fn(*args, **kwargs)

    # By this mark `remove_hook_from_module` finds and removes the wrapper.
    wrapper._accelerate_added_attribute = True
    return wrapper


def dispatch_model(
    model: nn.Module,
    device_map: dict[str, Union[str, int, torch.device]],
    main_device: Optional[torch.device] = None,
    state_dict: Optional[dict[str, torch.Tensor]] = None,
    offload_dir: Optional[Union[str, os.PathLike]] = None,
    offload_index: Optional[dict[str, str]] = None,
    offload_buffers: bool = False,
    skip_keys: Optional[Union[str, list[str]]] = None,
    preload_module_classes: Optional[list[str]] = None,
    force_hooks: bool = False,
):
    check_device_map(model, device_map)

    # Quantized models that older bitsandbytes cannot move with `.to()` always get hooks.
    if getattr(model, "quantization_method", "bitsandbytes") == "bitsandbytes" and (
        (getattr(model, "is_loaded_in_8bit", False) and not is_bnb_available(min_version="0.48.0"))
        or (getattr(model, "is_loaded_in_4bit", False) and not is_bnb_available(min_version="0.43.2"))
    ):
        force_hooks = True

    devices = set(device_map.values())
    if len(devices) <= 1 and "disk" not in devices and not force_hooks:
        device = normalize_device(list(devices)[0])
        if torch.device(device).type == "tpu":
            # `.to()` unties weights on TPU.
            tied_params = find_tied_parameters(model)
            model.to(device)
            retie_parameters(model, tied_params)
        else:
            model.to(device)
        model.hf_device_map = dict(device_map)
        return model

    if main_device is None:
        main_device = next(iter(devices - {"cpu", "disk"}), "cpu")
    if main_device != "cpu" and state_dict is None:
        cpu_modules = [name for name, device in device_map.items() if device == "cpu"]
        if cpu_modules:
            state_dict = extract_submodules_state_dict(model.state_dict(), cpu_modules)

    disk_modules = [name for name, device in device_map.items() if device == "disk"]
    if disk_modules and offload_index is None:
        if offload_dir is None:
            raise ValueError(
                "We need an `offload_dir` to dispatch this model according to this `device_map`, the following submodules "
                f"need to be offloaded: {', '.join(disk_modules)}."
            )
        if not _has_offload_index(offload_dir):
            offload_state_dict(offload_dir, extract_submodules_state_dict(model.state_dict(), disk_modules))

    offloaded_devices = ["disk"] if main_device in ("cpu", "mps") else ["cpu", "disk"]
    execution_device = {name: main_device if d in ("cpu", "disk") else d for name, d in device_map.items()}
    execution_device[""] = main_device
    offload = {name: device in offloaded_devices for name, device in device_map.items()}
    save_folder = offload_dir if disk_modules else None
    weights_map = None
    if state_dict is not None or save_folder is not None or offload_index is not None:
        weights_map = OffloadedWeightsLoader(
            state_dict=state_dict,
            save_folder=save_folder,
            index=offload_index,
            device=main_device if offload_index is not None else None,
        )

    # Keyed by the data pointer of each tied parameter; the hooks fill in the copy made on each device so that a
    # tied weight is allocated once per device. Meta tensors (disk offload) have no pointer to go by.
    tied_params = find_tied_parameters(model)
    tied_params_map = {}
    for group in tied_params:
        for name in group:
            param = recursive_getattr(model, name)
            if param.device.type != "meta":
                tied_params_map[param.data_ptr()] = {}

    attach_align_device_hook_on_blocks(
        model,
        execution_device=execution_device,
        offload=offload,
        offload_buffers=offload_buffers,
        weights_map=weights_map,
        skip_keys=skip_keys,
        preload_module_classes=preload_module_classes,
        tied_params_map=tied_params_map,
    )

    offloaded_to = " and ".join(device for device in devices if device in ("cpu", "disk"))
    if offloaded_to:
        logger.warning(f"Some parameters are on the meta device because they were offloaded to the {offloaded_to}.")

    # Attaching the hooks may have untied the weights.
    retie_parameters(model, tied_params)

    model.to = _warn_on_move(model.to, model)
    device_type, _ = get_torch_accelerator_backend()
    if device_type is not None and hasattr(model, device_type):
        setattr(model, device_type, _warn_on_move(getattr(model, device_type), model))

    if len(devices - {"cpu", "disk"}) > 1 and not check_cuda_p2p_ib_support():
        logger.warning(
            "We've detected an older driver with an RTX 4000 series GPU. These drivers have issues with P2P. "
            "This can affect the multi-gpu inference when using accelerate device_map."
            "Please make sure to update your driver to the latest version which resolves this."
        )

    model.hf_device_map = dict(device_map)
    return model


def load_checkpoint_and_dispatch(
    model: nn.Module,
    checkpoint: Union[str, os.PathLike],
    device_map: Optional[Union[str, dict[str, Union[int, str, torch.device]]]] = None,
    max_memory: Optional[dict[Union[int, str], Union[int, str]]] = None,
    no_split_module_classes: Optional[list[str]] = None,
    offload_folder: Optional[Union[str, os.PathLike]] = None,
    offload_buffers: bool = False,
    dtype: Optional[Union[str, torch.dtype]] = None,
    offload_state_dict: Optional[bool] = None,
    skip_keys: Optional[Union[str, list[str]]] = None,
    preload_module_classes: Optional[list[str]] = None,
    force_hooks: bool = False,
    strict: bool = False,
    full_state_dict: bool = True,
    broadcast_from_rank0: bool = False,
):
    if isinstance(device_map, str):
        if device_map not in ["auto", "balanced", "balanced_low_0", "sequential"]:
            raise ValueError(
                "If passing a string for `device_map`, please choose 'auto', 'balanced', 'balanced_low_0' or 'sequential'."
            )
        if device_map != "sequential":
            max_memory = get_balanced_memory(
                model,
                max_memory=max_memory,
                no_split_module_classes=no_split_module_classes,
                dtype=dtype,
                low_zero=(device_map == "balanced_low_0"),
            )
        device_map = infer_auto_device_map(
            model,
            max_memory=max_memory,
            no_split_module_classes=no_split_module_classes,
            dtype=dtype,
            offload_buffers=offload_buffers,
        )
    if offload_state_dict is None and device_map is not None and "disk" in device_map.values():
        offload_state_dict = True
    load_checkpoint_in_model(
        model,
        checkpoint,
        device_map=device_map,
        offload_folder=offload_folder,
        dtype=dtype,
        offload_state_dict=offload_state_dict,
        offload_buffers=offload_buffers,
        strict=strict,
        full_state_dict=full_state_dict,
        broadcast_from_rank0=broadcast_from_rank0,
    )
    if device_map is None:
        return model
    return dispatch_model(
        model,
        device_map=device_map,
        offload_dir=offload_folder,
        offload_buffers=offload_buffers,
        skip_keys=skip_keys,
        preload_module_classes=preload_module_classes,
        force_hooks=force_hooks,
    )


def attach_layerwise_casting_hooks(
    module: torch.nn.Module,
    storage_dtype: torch.dtype,
    compute_dtype: torch.dtype,
    skip_modules_pattern: Optional[Union[str, tuple[str, ...]]] = None,
    skip_modules_classes: Optional[tuple[type[torch.nn.Module], ...]] = None,
    non_blocking: bool = False,
) -> None:
    """Hooks the supported leaf layers; `skip_modules_pattern` holds regexes searched in each layer's dotted name."""

    def attach(module, name):
        if (skip_modules_classes is not None and isinstance(module, skip_modules_classes)) or (
            skip_modules_pattern is not None and any(re.search(pattern, name) for pattern in skip_modules_pattern)
        ):
            logger.debug(f'Skipping layerwise casting for layer "{name}"')
        elif isinstance(module, SUPPORTED_PYTORCH_LAYERS_FOR_UPCASTING):
            logger.debug(f'Applying layerwise casting to layer "{name}"')
            add_hook_to_module(module, LayerwiseCastingHook(storage_dtype, compute_dtype, non_blocking), append=True)
        else:
            for child_name, child in module.named_children():
                attach(child, f"{name}.{child_name}" if name else child_name)

    attach(module, "")


def _refuse_recurrent_layers_under_sequence_parallelism(model: nn.Module):
    config = getattr(model, "config", None)
    if hasattr(config, "get_text_config"):
        config = config.get_text_config()
    recurrent = sorted({t for t in getattr(config, "layer_types", None) or [] if "linear_attention" in t})
    if recurrent:
        raise ValueError(
            f"Sequence parallelism does not support attention layers of type {recurrent} (model "
            f"{model.__class__.__name__}). Those layers carry a recurrent state along the sequence and "
            "bypass the attention interface, so sharding the sequence restarts the state on every rank "
            "and produces wrong gradients without failing. Use a full-attention model, or disable "
            "sequence parallelism. If the model exchanges that state across the sequence parallel ranks "
            "itself, set `DeepSpeedSequenceParallelConfig(sp_allow_recurrent_layers=True)`."
        )


def _drop_attention_mask(_module, args, kwargs):
    if "attention_mask" in kwargs:
        kwargs["attention_mask"] = None
        kwargs["is_causal"] = True
    return args, kwargs


def _attach_context_parallel_hooks(model: nn.Module):
    """Makes every `*self_attn` module run full causal attention, the only kind context parallelism expresses."""
    if not getattr(model, "supports_context_parallel", True):
        raise ValueError(
            f"{model.__class__.__name__} does not support context parallelism. Context parallelism can "
            "only express full causal attention: the per-layer mask has to be dropped, so a layer using "
            "a stricter mask (sliding-window or chunked) would silently be trained with full causal "
            "attention instead, and a layer carrying a recurrent state along the sequence never has that "
            "state exchanged between ranks. Use a full-attention model, or disable context parallelism."
        )
    for name, module in model.named_modules():
        if name.endswith("self_attn"):
            # Prepended, so that no other hook sees the attention mask first.
            module.register_forward_pre_hook(_drop_attention_mask, with_kwargs=True, prepend=True)
