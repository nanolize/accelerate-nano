import copy
import functools
import os
import re
import shutil
import warnings
from collections import defaultdict
from collections.abc import Iterable
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Callable, Union

import torch

from ..logging import get_logger
from .constants import FSDP_MODEL_NAME, OPTIMIZER_NAME, SAFE_WEIGHTS_NAME, WEIGHTS_NAME
from .dataclasses import get_module_class_from_name
from .modeling import get_non_persistent_buffers, is_peft_model
from .other import get_module_children_bottom_up, is_compiled_module, save
from .versions import is_torch_version


logger = get_logger(__name__)

# torch.distributed is imported inside the functions: it is slow to import and absent from some builds.


def enable_fsdp_ram_efficient_loading():
    # Both are read by `transformers.modeling_utils.is_fsdp_enabled`.
    os.environ.setdefault("ACCELERATE_USE_FSDP", "True")
    os.environ["FSDP_CPU_RAM_EFFICIENT_LOADING"] = "True"


def disable_fsdp_ram_efficient_loading():
    os.environ["FSDP_CPU_RAM_EFFICIENT_LOADING"] = "False"


def _get_model_state_dict(model, adapter_only=False, sd_options=None):
    """`sd_options` (FSDP2 only) are the `StateDictOptions` of torch's distributed checkpointing."""
    adapter = adapter_only and is_peft_model(model)
    if adapter and not (sd_options is not None and sd_options.full_state_dict):
        from peft import get_peft_model_state_dict

        return get_peft_model_state_dict(model, adapter_name=model.active_adapter)
    if sd_options is None:
        return model.state_dict()
    from torch.distributed.checkpoint.state_dict import get_model_state_dict

    if adapter:
        sd_options = replace(sd_options, ignore_frozen_params=True)
    return get_model_state_dict(model, options=sd_options)


def _set_model_state_dict(model, state_dict, adapter_only=False, sd_options=None):
    adapter = adapter_only and is_peft_model(model)
    if adapter and not (sd_options is not None and sd_options.full_state_dict):
        from peft import set_peft_model_state_dict

        return set_peft_model_state_dict(model, state_dict, adapter_name=model.active_adapter)
    if sd_options is None:
        return model.load_state_dict(state_dict)
    from torch.distributed.checkpoint.state_dict import set_model_state_dict

    if adapter:
        sd_options = replace(sd_options, strict=False)
    return set_model_state_dict(model, state_dict, options=sd_options)


def _prepare_sd_options(fsdp_plugin):
    if fsdp_plugin.fsdp_version != 2:
        return None
    from torch.distributed.checkpoint.state_dict import StateDictOptions
    from torch.distributed.fsdp.fully_sharded_data_parallel import StateDictType

    return StateDictOptions(
        full_state_dict=fsdp_plugin.state_dict_type == StateDictType.FULL_STATE_DICT,
        cpu_offload=getattr(fsdp_plugin.state_dict_config, "offload_to_cpu", False),
        broadcast_from_rank0=getattr(fsdp_plugin.state_dict_config, "rank0_only", False),
    )


def _state_dict_context(fsdp_plugin, model):
    if fsdp_plugin.fsdp_version != 1:
        return nullcontext()
    from torch.distributed.fsdp.fully_sharded_data_parallel import FullyShardedDataParallel

    return FullyShardedDataParallel.state_dict_type(
        model, fsdp_plugin.state_dict_type, fsdp_plugin.state_dict_config, fsdp_plugin.optim_state_dict_config
    )


def _offload_full_state_dict(fsdp_plugin, accelerator):
    from torch.distributed.fsdp.fully_sharded_data_parallel import StateDictType

    if fsdp_plugin.state_dict_type == StateDictType.FULL_STATE_DICT:
        # FSDP fails with `offload_to_cpu=True` on a single GPU.
        is_multi_process = accelerator.num_processes > 1
        fsdp_plugin.state_dict_config.offload_to_cpu = is_multi_process
        fsdp_plugin.state_dict_config.rank0_only = is_multi_process


def _indexed(stem, index):
    return stem if index == 0 else f"{stem}_{index}"


def _save_state(state, path, start, done, dcp_key=None):
    """Saves to the file `path`, or with `dcp_key` as a distributed checkpoint `{dcp_key: state}` in that folder."""
    if dcp_key is not None:
        os.makedirs(path, exist_ok=True)
    logger.info(f"{start} {path}")
    if dcp_key is None:
        torch.save(state, path)
    else:
        import torch.distributed.checkpoint as dist_cp
        from torch.distributed.checkpoint.default_planner import DefaultSavePlanner

        dist_cp.save(
            state_dict={dcp_key: state}, storage_writer=dist_cp.FileSystemWriter(path), planner=DefaultSavePlanner()
        )
    logger.info(f"{done} {path}")


def _load_state(path, start, done, load=True):
    logger.info(f"{start} {path}")
    state = torch.load(path, weights_only=True) if load else {}
    logger.info(f"{done} {path}")
    return state


def _load_distributed(get_state, dcp_key, input_dir, name, start, done):
    """Fills `get_state()` from the distributed checkpoint `input_dir/name`, or `input_dir` when it has that name."""
    import torch.distributed.checkpoint as dist_cp
    from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner

    ckpt_dir = Path(input_dir)
    if ckpt_dir.name != name:
        ckpt_dir = ckpt_dir / name
    logger.info(f"{start} {ckpt_dir}")
    state = {dcp_key: get_state()}
    dist_cp.load(state_dict=state, storage_reader=dist_cp.FileSystemReader(ckpt_dir), planner=DefaultLoadPlanner())
    logger.info(f"{done} {ckpt_dir}")
    return state[dcp_key]


def save_fsdp_model(fsdp_plugin, accelerator, model, output_dir, model_index=0, adapter_only=False, use_dcp=True):
    from torch.distributed.fsdp.fully_sharded_data_parallel import StateDictType

    os.makedirs(output_dir, exist_ok=True)
    _offload_full_state_dict(fsdp_plugin, accelerator)
    sd_options = _prepare_sd_options(fsdp_plugin)
    messages = ("Saving model to", "Model saved to")
    rank = accelerator.process_index
    with _state_dict_context(fsdp_plugin, model):
        state_dict = _get_model_state_dict(model, adapter_only=adapter_only, sd_options=sd_options)
        if fsdp_plugin.state_dict_type == StateDictType.FULL_STATE_DICT:
            if rank == 0:
                file = os.path.join(output_dir, f"{_indexed(FSDP_MODEL_NAME, model_index)}.bin")
                _save_state(state_dict, file, *messages)
        elif fsdp_plugin.state_dict_type == StateDictType.LOCAL_STATE_DICT:  # FSDP1 only
            file = os.path.join(output_dir, f"{_indexed(FSDP_MODEL_NAME, model_index)}_rank{rank}.bin")
            _save_state(state_dict, file, *messages)
        elif fsdp_plugin.state_dict_type == StateDictType.SHARDED_STATE_DICT:
            if use_dcp:
                ckpt_dir = os.path.join(output_dir, f"{FSDP_MODEL_NAME}_{model_index}")
                _save_state(state_dict, ckpt_dir, *messages, dcp_key="model")
            else:
                file = os.path.join(output_dir, f"{FSDP_MODEL_NAME}_{model_index}_rank{rank}.bin")
                _save_state(state_dict, file, *messages)


def load_fsdp_model(fsdp_plugin, accelerator, model, input_dir, model_index=0, adapter_only=False, use_dcp=True):
    from torch.distributed.fsdp.fully_sharded_data_parallel import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp.fully_sharded_data_parallel import StateDictType

    accelerator.wait_for_everyone()
    _offload_full_state_dict(fsdp_plugin, accelerator)
    sd_options = _prepare_sd_options(fsdp_plugin)
    messages = ("Loading model from", "Model loaded from")
    rank = accelerator.process_index
    with _state_dict_context(fsdp_plugin, model):
        if fsdp_plugin.state_dict_type == StateDictType.FULL_STATE_DICT:
            if type(model) is not FSDP and rank != 0 and not accelerator.is_fsdp2:
                if not fsdp_plugin.sync_module_states and fsdp_plugin.fsdp_version == 1:
                    raise ValueError(
                        "Set the `sync_module_states` flag to `True` so that model states are synced across processes when "
                        "initializing FSDP object"
                    )
                return
            # With FSDP2 the weights are broadcast from rank 0, the other ranks pass an empty state dict.
            state_dict = _load_state(
                os.path.join(input_dir, f"{_indexed(FSDP_MODEL_NAME, model_index)}.bin"),
                *messages,
                load=not accelerator.is_fsdp2 or accelerator.is_main_process,
            )
        elif fsdp_plugin.state_dict_type == StateDictType.LOCAL_STATE_DICT:
            file = os.path.join(input_dir, f"{_indexed(FSDP_MODEL_NAME, model_index)}_rank{rank}.bin")
            state_dict = _load_state(file, *messages)
        elif fsdp_plugin.state_dict_type == StateDictType.SHARDED_STATE_DICT:
            if use_dcp:
                state_dict = _load_distributed(
                    lambda: _get_model_state_dict(model, adapter_only=adapter_only, sd_options=sd_options),
                    "model",
                    input_dir,
                    f"{FSDP_MODEL_NAME}_{model_index}",
                    *messages,
                )
            else:
                file = os.path.join(input_dir, f"{FSDP_MODEL_NAME}_{model_index}_rank{rank}.bin")
                state_dict = _load_state(file, *messages)
        load_result = _set_model_state_dict(model, state_dict, adapter_only=adapter_only, sd_options=sd_options)
    accelerator.wait_for_everyone()
    return load_result


def _unwrap_optimizer(optimizer):
    from ..optimizer import AcceleratedOptimizer

    while isinstance(optimizer, AcceleratedOptimizer):
        optimizer = optimizer.optimizer
    return optimizer


def _optimizer_state_dict(fsdp_plugin, model, optimizer, sd_options):
    if fsdp_plugin.fsdp_version == 2:
        from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict

        return get_optimizer_state_dict(model, _unwrap_optimizer(optimizer), options=sd_options)
    from torch.distributed.fsdp.fully_sharded_data_parallel import FullyShardedDataParallel

    return FullyShardedDataParallel.optim_state_dict(model, optimizer)


def save_fsdp_optimizer(fsdp_plugin, accelerator, optimizer, model, output_dir, optimizer_index=0, use_dcp=True):
    from torch.distributed.fsdp.fully_sharded_data_parallel import StateDictType

    os.makedirs(output_dir, exist_ok=True)
    sd_options = _prepare_sd_options(fsdp_plugin)
    messages = ("Saving Optimizer state to", "Optimizer state saved in")
    with _state_dict_context(fsdp_plugin, model):
        optim_state = _optimizer_state_dict(fsdp_plugin, model, optimizer, sd_options)
        if fsdp_plugin.state_dict_type == StateDictType.FULL_STATE_DICT:
            if accelerator.process_index == 0:
                file = os.path.join(output_dir, f"{_indexed(OPTIMIZER_NAME, optimizer_index)}.bin")
                _save_state(optim_state, file, *messages)
        elif use_dcp:
            ckpt_dir = os.path.join(output_dir, f"{OPTIMIZER_NAME}_{optimizer_index}")
            _save_state(optim_state, ckpt_dir, *messages, dcp_key="optimizer")
        else:
            name = f"{OPTIMIZER_NAME}_{optimizer_index}_rank{accelerator.process_index}.bin"
            _save_state(optim_state, os.path.join(output_dir, name), *messages)


def load_fsdp_optimizer(
    fsdp_plugin, accelerator, optimizer, model, input_dir, optimizer_index=0, adapter_only=False, use_dcp=True
):
    from torch.distributed.fsdp.fully_sharded_data_parallel import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp.fully_sharded_data_parallel import StateDictType

    accelerator.wait_for_everyone()
    sd_options = _prepare_sd_options(fsdp_plugin)
    messages = ("Loading Optimizer from", "Optimizer loaded from")
    with _state_dict_context(fsdp_plugin, model):
        if fsdp_plugin.state_dict_type == StateDictType.FULL_STATE_DICT:
            optim_state = None
            if accelerator.process_index == 0 or not fsdp_plugin.optim_state_dict_config.rank0_only:
                optim_state = _load_state(
                    os.path.join(input_dir, f"{_indexed(OPTIMIZER_NAME, optimizer_index)}.bin"),
                    "Loading Optimizer state from",
                    "Optimizer state loaded from",
                )
        elif use_dcp:
            optim_state = _load_distributed(
                lambda: _optimizer_state_dict(fsdp_plugin, model, optimizer, sd_options),
                "optimizer",
                input_dir,
                f"{OPTIMIZER_NAME}_{optimizer_index}",
                *messages,
            )
        else:
            name = f"{OPTIMIZER_NAME}_{optimizer_index}_rank{accelerator.process_index}.bin"
            optim_state = _load_state(os.path.join(input_dir, name), *messages)

        if fsdp_plugin.fsdp_version == 1:
            optimizer.load_state_dict(
                FSDP.optim_state_dict_to_load(model=model, optim=optimizer, optim_state_dict=optim_state)
            )
        else:
            from torch.distributed.checkpoint.state_dict import set_optimizer_state_dict

            set_optimizer_state_dict(model, _unwrap_optimizer(optimizer), optim_state, options=sd_options)
    accelerator.wait_for_everyone()


def _distributed_checkpoint_to_merged_weights(checkpoint_dir: str, save_path: str, safe_serialization: bool = True):
    import torch.distributed.checkpoint as dist_cp
    import torch.distributed.checkpoint.format_utils as dist_cp_format_utils

    state_dict = {}
    save_path = Path(save_path)
    save_path.mkdir(exist_ok=True)
    dist_cp_format_utils._load_state_dict(
        state_dict,
        storage_reader=dist_cp.FileSystemReader(checkpoint_dir),
        planner=dist_cp_format_utils._EmptyStateDictLoadPlanner(),
        no_dist=True,
    )
    save_path = save_path / (SAFE_WEIGHTS_NAME if safe_serialization else WEIGHTS_NAME)
    # A checkpoint saved as {"model": {...}}.
    if len(state_dict) == 1:
        state_dict = next(iter(state_dict.values()))
    save(state_dict, save_path, safe_serialization=safe_serialization)
    return save_path


def merge_fsdp_weights(
    checkpoint_dir: str, output_path: str, safe_serialization: bool = True, remove_checkpoint_dir: bool = False
):
    """Merges a `SHARDED_STATE_DICT` checkpoint into one weights file in `output_path`, on the main process."""
    from accelerate.state import PartialState

    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.exists():
        has_model = (checkpoint_dir / "pytorch_model_fsdp_0").exists()
        has_optimizer = (checkpoint_dir / "optimizer_0").exists()
        err = f"Tried to load from {checkpoint_dir} but couldn't find a valid metadata file."
        if has_model and has_optimizer:
            err += (
                " However, potential model and optimizer checkpoint directories exist."
                f"Please pass in either {checkpoint_dir}/pytorch_model_fsdp_0 or {checkpoint_dir}/optimizer_0"
                "instead."
            )
        elif has_model:
            err += (
                " However, a potential model checkpoint directory exists."
                f"Please try passing in {checkpoint_dir}/pytorch_model_fsdp_0 instead."
            )
        elif has_optimizer:
            err += (
                " However, a potential optimizer checkpoint directory exists."
                f"Please try passing in {checkpoint_dir}/optimizer_0 instead."
            )
        raise ValueError(err)

    state = PartialState()
    if state.is_main_process:
        logger.info(f"Merging FSDP weights from {checkpoint_dir}")
        save_path = _distributed_checkpoint_to_merged_weights(checkpoint_dir, output_path, safe_serialization)
        logger.info(f"Successfully merged FSDP weights and saved to {save_path}")
        if remove_checkpoint_dir:
            logger.info(f"Removing old checkpoint directory {checkpoint_dir}")
            shutil.rmtree(checkpoint_dir)
    state.wait_for_everyone()


def ensure_weights_retied(param_init_fn, model: torch.nn.Module, device: torch.device):
    """Wraps `param_init_fn` so that the model's tied weights are tied again after it re-allocated them."""
    tied_names = getattr(model, "_tied_weights_keys", None)
    if not tied_names:
        return param_init_fn

    # id of each tied parameter -> the parameter that replaces it, known once the first module holding it is done.
    replacements = {}
    for name in tied_names:
        module_name, _, param_name = name.rpartition(".")
        replacements[id(getattr(model.get_submodule(module_name), param_name))] = None

    def param_init_fn_tied_param(module: torch.nn.Module):
        tied = [(id(p), n) for n, p in module.named_parameters(recurse=False) if id(p) in replacements]
        module = param_init_fn(module)
        for key, param_name in tied:
            if replacements[key] is None:
                replacements[key] = getattr(module, param_name)
            else:
                setattr(module, param_name, replacements[key])
        return module

    return param_init_fn_tied_param


def fsdp2_load_full_state_dict(accelerator, model: torch.nn.Module, full_sd: dict, cpu_offload: bool = False):
    """Broadcasts `full_sd` from the main process, the only one to hold it, into a sharded model on meta."""
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor, distribute_tensor

    meta_sharded_sd = model.state_dict()
    sharded_sd = {}
    for param_name, sharded_param in meta_sharded_sd.items():
        is_sharded = isinstance(sharded_param, DTensor)
        device = sharded_param.device_mesh.device_type if is_sharded else accelerator.device
        if accelerator.is_main_process:
            if param_name not in full_sd:
                raise KeyError(
                    f"Parameter '{param_name}' found in sharded model state dict but missing from full state dict. "
                    f"Full state dict has {len(full_sd)} keys, sharded has {len(meta_sharded_sd)} keys."
                )
            full_tensor = full_sd[param_name].detach().to(device)
            if isinstance(full_tensor, DTensor):
                # Left by tensor parallelism; a broadcast needs a local tensor.
                full_tensor = full_tensor.to_local()
            full_tensor = full_tensor.contiguous()
        else:
            full_tensor = torch.empty(sharded_param.size(), device=device, dtype=sharded_param.dtype)
        dist.broadcast(full_tensor, src=0, group=dist.group.WORLD)

        tensor = full_tensor
        if is_sharded:
            tensor = distribute_tensor(full_tensor, sharded_param.device_mesh, sharded_param.placements)
        # The tensor takes the dtype and contiguity of the model's own tensor (adapters expose plain attributes).
        module_name, _, tensor_name = param_name.rpartition(".")
        target = getattr(model.get_submodule(module_name), tensor_name)
        if full_tensor.dtype.is_floating_point and full_tensor.dtype != torch.float8_e4m3fn:
            tensor = tensor.to(dtype=target.dtype)
        if target is not None and target.is_contiguous():
            tensor = tensor.contiguous()
        # FSDP moves its own parameters back to the accelerator in forward, and no others.
        if cpu_offload and is_sharded:
            tensor = tensor.to("cpu")
        sharded_sd[param_name] = tensor

    # assign=True: nothing can be copied into parameters on the meta device.
    model.load_state_dict(sharded_sd, assign=True)
    return model


def fsdp2_switch_optimizer_parameters(optimizer: torch.optim.Optimizer, mapping: dict):
    """`mapping` is keyed by the bound `data_ptr` method of each original parameter."""
    try:
        for param_group in optimizer.param_groups:
            param_group["params"] = [mapping[p.data_ptr] for p in param_group["params"]]
    except KeyError:
        raise KeyError(
            "A parameter in the optimizer couldn't be switched to its sharded version. This breaks the training. Please raise an issue on GitHub."
        )


def fsdp2_apply_ac(accelerator, model: torch.nn.Module):
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper, offload_wrapper

    fsdp_plugin = accelerator.state.fsdp_plugin
    auto_wrap_policy_func = fsdp2_prepare_auto_wrap_policy(fsdp_plugin, model)
    for layer_name, layer in get_module_children_bottom_up(model, return_fqns=True)[:-1]:
        if auto_wrap_policy_func(layer):
            wrapped = checkpoint_wrapper(layer, preserve_rng_state=False)
            if fsdp_plugin.activation_checkpointing_offload:
                # Moves to host memory the inputs that the checkpoint keeps for its recomputation.
                wrapped = offload_wrapper(wrapped)
            model.set_submodule(layer_name, wrapped)
    return model


def _find_final_norm(model: torch.nn.Module) -> torch.nn.Module | None:
    """The last direct child of the base model whose class name contains `Norm`."""
    base_prefix = getattr(model, "base_model_prefix", "")
    base_model = getattr(model, base_prefix, None) if base_prefix else model
    if not isinstance(base_model, torch.nn.Module):
        return None
    final_norm = None
    for module in base_model.children():
        if "Norm" in type(module).__name__:
            final_norm = module
    return final_norm


def fsdp2_prepare_model(accelerator, model: torch.nn.Module) -> torch.nn.Module:
    from torch.distributed.fsdp import CPUOffloadPolicy, FSDPModule, MixedPrecisionPolicy, fully_shard

    if isinstance(model, FSDPModule) or (is_compiled_module(model) and isinstance(model._orig_mod, FSDPModule)):
        return model

    fsdp2_plugin = accelerator.state.fsdp_plugin
    fsdp2_plugin.set_auto_wrap_policy(model)
    mesh = getattr(accelerator, "torch_device_mesh", None)
    fsdp2_kwargs = {
        "reshard_after_forward": fsdp2_plugin.reshard_after_forward,
        "offload_policy": fsdp2_plugin.cpu_offload,
        # `fully_shard` accepts no `None` here.
        "mp_policy": fsdp2_plugin.mixed_precision_policy or MixedPrecisionPolicy(),
        "mesh": mesh[tuple(accelerator.parallelism_config.fsdp_dim_names)] if mesh is not None else None,
    }

    # bitsandbytes `Params4bit` cannot be moved to the meta device and back, so such models skip the RAM
    # efficient path. The frozen integer ones (the default uint8 storage) cannot become DTensors either.
    model_has_params4bit = False
    incompatible_params4bit = set()
    for param in model.parameters():
        if type(param).__name__ == "Params4bit":
            model_has_params4bit = True
            if not param.requires_grad and not param.is_floating_point() and not param.is_complex():
                incompatible_params4bit.add(param)
    ram_efficient = fsdp2_plugin.cpu_ram_efficient_loading and not model_has_params4bit

    if ram_efficient:
        # Non-persistent buffers are in no state dict and not sharded: they are registered again at the end.
        non_persistent_buffer_fqns = get_non_persistent_buffers(model, recurse=True, fqns=True)
        original_non_persistent_buffers = copy.deepcopy(
            {k: v for k, v in model.named_buffers() if k in non_persistent_buffer_fqns}
        )
        # The other ranks only need the shapes; on meta the upcast below costs them no memory.
        if not accelerator.is_main_process:
            model = model.to(torch.device("meta"))

    # FSDP2 wants one dtype for the trainable parameters of a group: they are kept in fp32 and
    # `MixedPrecisionPolicy.param_dtype` casts them for the computation.
    if accelerator.mixed_precision != "no" and not model_has_params4bit:
        upcasted_params = []
        for name, param in model.named_parameters():
            if param.requires_grad and param.dtype != torch.float32:
                upcasted_params.append(name)
                param.data = param.data.to(torch.float32)
        if accelerator.is_main_process and upcasted_params:
            logger.info(
                "FSDP upcast of low precision parameters to fp32 (since mixed_precision != 'no') may affect the precision of model checkpoints. "
                f"This effects {len(upcasted_params)} parameters: {upcasted_params}..."
            )

    # Taken after the upcast, to have the dtypes `fully_shard` produces.
    original_sd = model.state_dict()
    ignored_modules_device = accelerator.device
    if ram_efficient:
        # Sharded on meta, where `fully_shard` leaves it: on the accelerator the weights would be held twice.
        model = model.to(torch.device("meta"))
        # Ignored modules stay on meta until their checkpoint tensors are loaded.
        ignored_modules_device = None
        # Without this, references to the tied weights stay behind and use more VRAM.
        if hasattr(model, "tie_weights"):
            model.tie_weights()

    # Collected here, since moving to meta and tying weights can replace the parameter objects.
    supports_ignored_params = is_torch_version(">=", "2.7.0")
    if supports_ignored_params and fsdp2_plugin.ignored_modules is not None:
        fsdp2_kwargs["ignored_params"] = get_parameters_from_modules(
            fsdp2_plugin.ignored_modules, model, ignored_modules_device
        )
    if incompatible_params4bit and supports_ignored_params:
        fsdp2_kwargs["ignored_params"] = set(fsdp2_kwargs.get("ignored_params", set())) | incompatible_params4bit
        if accelerator.is_main_process:
            warnings.warn(
                f"Found {len(incompatible_params4bit)} non-floating frozen Params4bit. "
                "Excluding from FSDP2 sharding to prevent quant_state corruption."
                "To enable memory-efficient sharding of 4-bit weights, set"
                "bnb_4bit_quant_storage to a floating dtype (e.g. bf16)."
            )

    auto_wrap_policy_func = fsdp2_prepare_auto_wrap_policy(fsdp2_plugin, model)
    if auto_wrap_policy_func is not None:
        # Every registration of a module counts, which `children()` would not tell for a module registered twice.
        module_ref_counts = defaultdict(int)
        for parent in model.modules():
            for child in parent._modules.values():
                if child is not None:
                    module_ref_counts[child] += 1
        # A checkpoint wrapper is sharded in place of the module it wraps, unless that is also used elsewhere.
        inner_modules_to_skip_sharding = {
            module._checkpoint_wrapped_module
            for module in model.modules()
            if hasattr(module, "_checkpoint_wrapped_module")
            and auto_wrap_policy_func(module)
            and module_ref_counts[module._checkpoint_wrapped_module] == 1
        }
        for module in get_module_children_bottom_up(model)[:-1]:
            if module in inner_modules_to_skip_sharding or isinstance(module, FSDPModule):
                continue
            if auto_wrap_policy_func(module):
                fully_shard(module, **fsdp2_kwargs)

    # The input embedding and the tail (final norm, output embedding) get their own groups; the tail, used
    # at the end of forward and the start of backward, is not resharded in between.
    input_embed = getattr(model, "get_input_embeddings", lambda: None)()
    output_embed = getattr(model, "get_output_embeddings", lambda: None)()
    input_weight = getattr(input_embed, "weight", None)
    is_weights_tied = input_weight is not None and input_weight is getattr(output_embed, "weight", None)
    if not is_weights_tied and input_embed is not None and not isinstance(input_embed, FSDPModule):
        fully_shard(input_embed, **fsdp2_kwargs)
    # Tied embeddings must be in one group (torch >= 2.13 refuses a parameter seen by two groups), the input
    # embedding first so that the group is gathered at the start of forward.
    tail_modules = [_find_final_norm(model), output_embed]
    if is_weights_tied:
        tail_modules.insert(1, input_embed)
    tail = [m for m in tail_modules if m is not None and not isinstance(m, FSDPModule)]
    if tail:
        fully_shard(tail, **{**fsdp2_kwargs, "reshard_after_forward": False})

    if not isinstance(model, FSDPModule):
        # Without `reshard_after_forward` torch decides, which is False for the root.
        fully_shard(model, **{k: v for k, v in fsdp2_kwargs.items() if k != "reshard_after_forward"})

    if ram_efficient:
        # Only rank 0 has the weights. With CPU offloading they stay on CPU after distribution.
        fsdp2_load_full_state_dict(
            accelerator, model, original_sd, cpu_offload=isinstance(fsdp2_plugin.cpu_offload, CPUOffloadPolicy)
        )
        for fqn, buffer_tensor in original_non_persistent_buffers.items():
            parent_fqn, _, buffer_name = fqn.rpartition(".")
            parent = model.get_submodule(parent_fqn) if parent_fqn else model
            parent.register_buffer(buffer_name, buffer_tensor.to(accelerator.device), persistent=False)
        # Loading the state dict untied the weights again (the loss differs slightly without this).
        if hasattr(model, "tie_weights"):
            model.tie_weights()
    return model


def fsdp2_prepare_auto_wrap_policy(fsdp2_plugin, model: torch.nn.Module) -> Callable[[torch.nn.Module], bool] | None:
    """A predicate telling which modules get an FSDP group of their own; None when the plugin has no known policy."""
    from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy, transformer_auto_wrap_policy

    fn = fsdp2_plugin.auto_wrap_policy
    if isinstance(fn, functools.partial):
        fn = fn.func

    if fn is transformer_auto_wrap_policy:
        names = fsdp2_plugin.transformer_cls_names_to_wrap
        if names is None:
            # `_no_split_modules` may name classes that this model does not instantiate.
            names = [
                name
                for name in getattr(model, "_no_split_modules", None) or []
                if get_module_class_from_name(model, name) is not None
            ]
        classes = set()
        for name in names:
            cls = get_module_class_from_name(model, name)
            if cls is None:
                raise ValueError(f"Could not find the transformer layer class {name} in the model.")
            classes.add(cls)
        classes = tuple(classes)

        def policy(module: torch.nn.Module) -> bool:
            # A layer wrapped for activation checkpointing still gets its own group.
            return bool(classes) and isinstance(getattr(module, "_checkpoint_wrapped_module", module), classes)

    elif fn is size_based_auto_wrap_policy:

        def policy(module: torch.nn.Module) -> bool:
            return sum(p.numel() for p in module.parameters()) > fsdp2_plugin.min_num_params

    else:
        return None
    return policy


def get_fsdp2_grad_scaler(**kwargs):
    from torch.amp.grad_scaler import GradScaler

    return GradScaler(**kwargs)


def fsdp2_canonicalize_names(named_params: dict) -> dict:
    """Removes what activation checkpointing and compilation add to parameter names."""

    def canonical(name):
        name = name.replace("._checkpoint_wrapped_module", "")
        if name.startswith("_orig_mod."):
            name = name.replace("_orig_mod.", "")
        return name.replace("._orig_mod", "")

    return {canonical(k): v for k, v in named_params.items()}


def get_parameters_from_modules(
    modules: Union[Iterable[torch.nn.Module], str], model, device
) -> set[torch.nn.Parameter]:
    """`modules` may be a regex matched against the full names of the model's modules."""
    if modules is None:
        return set()
    if isinstance(modules, str):
        pattern = re.compile(modules)
        modules = [module for name, module in model.named_modules() if pattern.fullmatch(name)]
    parameters = set()
    for module in modules:
        if device is not None:
            module.to(device)
        parameters.update(module.parameters())
    return parameters
