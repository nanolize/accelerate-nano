# Copyright 2021 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0; see the LICENSE file of the repository.

from __future__ import annotations

import logging
import os
import threading
import warnings
import weakref
from contextlib import contextmanager
from functools import partial
from typing import Any, Callable

import torch

from .utils import (
    DistributedType,
    DynamoBackend,
    GradientAccumulationPlugin,
    check_cuda_fp8_capability,
    check_cuda_p2p_ib_support,
    deepspeed_required,
    get_cpu_distributed_information,
    get_distributed_backend,
    get_int_from_env,
    get_physical_cpu_count,
    get_torch_accelerator_backend,
    is_datasets_available,
    is_deepspeed_available,
    is_fp8_available,
    is_habana_gaudi1,
    is_mlu_available,
    is_musa_available,
    is_npu_available,
    is_sdaa_available,
    is_torch_xla_available,
    parse_choice_from_env,
    parse_flag_from_env,
    set_numa_affinity,
)
from .utils.dataclasses import SageMakerDistributedType


if is_torch_xla_available():
    import torch_xla.core.xla_model as xm
    import torch_xla.runtime as xr

if is_mlu_available(check_device=False):
    import torch_mlu  # noqa: F401

if is_sdaa_available(check_device=False):
    import torch_sdaa  # noqa: F401

if is_musa_available(check_device=False):
    import torch_musa  # noqa: F401

if is_npu_available(check_device=False):
    import torch_npu  # noqa: F401

logger = logging.getLogger(__name__)

# one process per device of an accelerator, without DeepSpeed, FSDP or Megatron-LM on top
_MULTI_DEVICE_TYPES = (
    DistributedType.MULTI_GPU,
    DistributedType.MULTI_MLU,
    DistributedType.MULTI_SDAA,
    DistributedType.MULTI_MUSA,
    DistributedType.MULTI_SUPA,
    DistributedType.MULTI_NPU,
    DistributedType.MULTI_XPU,
    DistributedType.MULTI_HPU,
    DistributedType.MULTI_NEURON,
)


def _env_true(name: str, default: str = "false") -> bool:
    return os.environ.get(name, default).lower() == "true"


def _local_rank() -> int:
    # -1 outside of a distributed launch
    return int(os.environ.get("LOCAL_RANK", -1))


def is_initialized() -> bool:
    return AcceleratorState._shared_state != {}


def do_nothing(*args, **kwargs):
    return None


class ThreadLocalSharedDict(threading.local):
    # Descriptor giving each thread its own state dict: on TPUs every thread is one of the processes.
    def __init__(self, thread_local: bool = False):
        self._storage = {}

    def __get__(self, obj, objtype=None):
        return self._storage

    def __set__(self, obj, value):
        self._storage = value


SharedDict = dict if not is_torch_xla_available() else ThreadLocalSharedDict


class PartialState:
    # Every instance shares its attributes: device, distributed_type, num_processes, process_index,
    # local_process_index, backend, debug and fork_launched.
    _shared_state = SharedDict()
    _known_attrs = [
        "_cpu",
        "_mixed_precision",
        "_shared_state",
        "backend",
        "debug",
        "device",
        "distributed_type",
        "fork_launched",
        "local_process_index",
        "num_processes",
        "process_index",
    ]

    def __init__(self, cpu: bool = False, **kwargs):
        self.__dict__ = self._shared_state
        if not self.initialized:
            self._cpu = cpu
            self.backend = None
            env_device = os.environ.get("ACCELERATE_TORCH_DEVICE", None)
            self.device = torch.device(env_device) if env_device is not None else None
            self.debug = parse_flag_from_env("ACCELERATE_DEBUG_MODE")
            use_sagemaker_dp = kwargs.pop("_use_sagemaker_dp", None)
            dist_information = None
            if use_sagemaker_dp is None:
                use_sagemaker_dp = (
                    _env_true("ACCELERATE_USE_SAGEMAKER")
                    and os.environ.get("ACCELERATE_SAGEMAKER_DISTRIBUTED_TYPE") != SageMakerDistributedType.NO
                )

            original_backend = kwargs.pop("backend", None)
            backend, distributed_type = self._prepare_backend(cpu, use_sagemaker_dp, original_backend)
            if original_backend is not None and backend != original_backend:
                raise ValueError(f"Your assigned backend {original_backend} is not available, please use {backend}")
            self.backend = backend
            self.distributed_type = distributed_type
            use_deepspeed = False
            if not cpu and self.backend != "xla" and _local_rank() != -1:
                if _env_true("ACCELERATE_USE_DEEPSPEED"):
                    if not is_deepspeed_available():
                        raise ImportError(
                            "DeepSpeed is not available => install it using `pip3 install deepspeed` or build it from source"
                        )
                    from deepspeed import comm as dist

                    if not dist.is_initialized():
                        self._set_sdaa_device()
                        dist.init_distributed(dist_backend=self.backend, auto_mpi_discovery=False, **kwargs)
                    # DeepSpeed's `init_distributed` has set up the process group.
                    use_deepspeed = True
                elif self.distributed_type is not DistributedType.MULTI_CPU and not torch.distributed.is_initialized():
                    self._set_sdaa_device()
                    # FSDP gathers full state dicts and offloaded parameters on the CPU, which needs gloo.
                    if (
                        self.backend in ("nccl", "xccl")
                        and _env_true("ACCELERATE_USE_FSDP")
                        and (
                            _env_true("FSDP_OFFLOAD_PARAMS")
                            or os.environ.get("FSDP_STATE_DICT_TYPE", "SHARDED_STATE_DICT") == "FULL_STATE_DICT"
                        )
                    ):
                        self.backend = "cuda:nccl,cpu:gloo" if self.backend == "nccl" else "xpu:xccl,cpu:gloo"
                    torch.distributed.init_process_group(backend=self.backend, **kwargs)

            if self.distributed_type == DistributedType.MULTI_CPU:
                dist_information = get_cpu_distributed_information()
                os.environ["RANK"] = str(dist_information.rank)
                os.environ["WORLD_SIZE"] = str(dist_information.world_size)
                os.environ["LOCAL_RANK"] = str(dist_information.local_rank)
                os.environ["LOCAL_WORLD_SIZE"] = str(dist_information.local_world_size)
                if not os.environ.get("MASTER_PORT", None):
                    os.environ["MASTER_PORT"] = "29500"
                if (
                    not os.environ.get("MASTER_ADDR", None)
                    and dist_information.local_world_size != dist_information.world_size
                    and self.backend != "mpi"
                ):
                    raise ValueError(
                        "Tried to launch on distributed with multinode, but `MASTER_ADDR` env was not set, "
                        "please try exporting rank 0's hostname as `MASTER_ADDR`"
                    )
                kwargs["rank"] = dist_information.rank
                kwargs["world_size"] = dist_information.world_size

                if get_int_from_env(["OMP_NUM_THREADS"], 0) == 0:
                    num_cpu_threads_per_process = max(
                        int(get_physical_cpu_count() / dist_information.local_world_size), 1
                    )
                    torch.set_num_threads(num_cpu_threads_per_process)
                    warnings.warn(
                        f"OMP_NUM_THREADS/MKL_NUM_THREADS unset, we set it at {num_cpu_threads_per_process} to improve oob"
                        " performance."
                    )

                if not torch.distributed.is_initialized():
                    torch.distributed.init_process_group(backend=self.backend, **kwargs)

            if self.backend is None:
                self.distributed_type = DistributedType.NO
                self.num_processes = 1
                self.process_index = 0
                self.local_process_index = 0
            elif self.backend == "xla":
                self.set_device()
                xm.set_replication(self.device, xm.get_xla_supported_devices())
                self.num_processes = xr.world_size()
                self.process_index = xr.global_ordinal()
                if is_torch_xla_available(check_is_tpu=True):
                    self.local_process_index = xm.get_local_ordinal()
                else:
                    self.local_process_index = _local_rank()
            else:
                self.num_processes = torch.distributed.get_world_size()
                self.process_index = torch.distributed.get_rank()
                self.local_process_index = _local_rank() if dist_information is None else dist_information.local_rank
            self.set_device()
            if use_deepspeed:
                self.distributed_type = DistributedType.DEEPSPEED

            if parse_flag_from_env("ACCELERATE_CPU_AFFINITY", False):
                set_numa_affinity(self.local_process_index)

            if (
                self.device.type == "cuda"
                and not check_cuda_p2p_ib_support()
                and ("NCCL_P2P_DISABLE" not in os.environ or "NCCL_IB_DISABLE" not in os.environ)
            ):
                raise NotImplementedError(
                    "Using RTX 4000 series doesn't support faster communication broadband via P2P or IB. "
                    'Please set `NCCL_P2P_DISABLE="1"` and `NCCL_IB_DISABLE="1" or use `accelerate launch` which '
                    "will do this automatically."
                )

        self.fork_launched = parse_flag_from_env("FORK_LAUNCHED", 0)

    def _set_sdaa_device(self):
        if self.backend == "tccl":
            torch.sdaa.set_device(f"sdaa:{os.environ.get('LOCAL_RANK', -1)}")

    def __repr__(self) -> str:
        return (
            f"Distributed environment: {self.distributed_type}{('  Backend: ' + self.backend) if self.backend else ''}\n"
            f"Num processes: {self.num_processes}\n"
            f"Process index: {self.process_index}\n"
            f"Local process index: {self.local_process_index}\n"
            f"Device: {self.device}\n"
        )

    @staticmethod
    def _reset_state():
        PartialState._shared_state.clear()

    @property
    def initialized(self) -> bool:
        return self._shared_state != {}

    @property
    def use_distributed(self):
        return self.distributed_type != DistributedType.NO and self.num_processes > 1

    @property
    def is_last_process(self) -> bool:
        return self.process_index == self.num_processes - 1

    # With Megatron-LM the last process is the main one.
    @property
    def is_main_process(self) -> bool:
        if self.distributed_type == DistributedType.MEGATRON_LM:
            return self.is_last_process
        return self.process_index == 0

    @property
    def is_local_main_process(self) -> bool:
        if self.distributed_type == DistributedType.MEGATRON_LM:
            return self.is_last_process
        return self.local_process_index == 0

    def wait_for_everyone(self):
        if self.distributed_type in (*_MULTI_DEVICE_TYPES, DistributedType.DEEPSPEED, DistributedType.FSDP):
            torch.distributed.barrier(device_ids=[self.local_process_index])
        elif self.distributed_type == DistributedType.MULTI_CPU:
            torch.distributed.barrier()
        elif self.distributed_type == DistributedType.XLA:
            xm.rendezvous("accelerate.utils.wait_for_everyone")

    def _goes_first(self, is_main: bool):
        if not is_main:
            self.wait_for_everyone()

        yield

        if is_main:
            self.wait_for_everyone()

    @contextmanager
    def split_between_processes(self, inputs: list | tuple | dict | torch.Tensor, apply_padding: bool = False):
        # Yields the slice of `inputs` of this process (of each value, for a dict, which is changed in place);
        # the first processes get the extra items. With `apply_padding` the last item is repeated so that
        # every process gets as many items as the first one.
        if self.num_processes == 1:
            yield inputs
            return
        length = len(inputs)
        if isinstance(inputs, dict):
            length = len(inputs[list(inputs.keys())[0]])
            if not all(len(v) == length for v in inputs.values()):
                raise ValueError("All values in the dictionary must have the same length")
        num_samples_per_process, num_extras = divmod(length, self.num_processes)
        start_index = self.process_index * num_samples_per_process + min(self.process_index, num_extras)
        end_index = start_index + num_samples_per_process + (1 if self.process_index < num_extras else 0)
        padded_length = num_samples_per_process + (1 if num_extras > 0 else 0)

        def split(inputs):
            if isinstance(inputs, (list, tuple, torch.Tensor)):
                result = inputs[start_index:end_index]
                if not apply_padding:
                    return result
                if isinstance(result, torch.Tensor):
                    from accelerate.utils import pad_across_processes, send_to_device

                    return pad_across_processes(
                        send_to_device(result, self.device), pad_index=send_to_device(inputs[-1], self.device)
                    )
                padding = [inputs[-1]] * (padded_length - len(result))
                return result + (tuple(padding) if isinstance(result, tuple) else padding)
            if isinstance(inputs, dict):
                for key in inputs.keys():
                    inputs[key] = split(inputs[key])
                return inputs
            if is_datasets_available():
                from datasets import Dataset

                if isinstance(inputs, Dataset):
                    indices = list(range(min(start_index, len(inputs)), min(end_index, len(inputs))))
                    if apply_padding:
                        indices += [len(inputs) - 1] * (padded_length - len(indices))
                    return inputs.select(indices)
            return inputs

        yield split(inputs)

    @contextmanager
    def main_process_first(self):
        yield from self._goes_first(self.is_main_process)

    @contextmanager
    def local_main_process_first(self):
        yield from self._goes_first(self.is_local_main_process)

    # The `on_*` decorators return `function` on the processes they name, and whenever the run is not
    # distributed, and a function that does nothing on the others.
    def _only_if(self, condition: bool, function):
        return function if condition or not self.use_distributed else do_nothing

    def on_main_process(self, function: Callable[..., Any] | None = None):
        if not self.initialized:
            raise ValueError("The `PartialState` or `Accelerator` must be initialized before calling this function.")
        return self._only_if(self.is_main_process, function)

    def on_local_main_process(self, function: Callable[..., Any] | None = None):
        return self._only_if(self.is_local_main_process, function)

    def on_last_process(self, function: Callable[..., Any]):
        return self._only_if(self.is_last_process, function)

    def on_process(self, function: Callable[..., Any] | None = None, process_index: int | None = None):
        if function is None:
            return partial(self.on_process, process_index=process_index)
        return self._only_if(self.process_index == process_index, function)

    def on_local_process(self, function: Callable[..., Any] | None = None, local_process_index: int | None = None):
        if function is None:
            return partial(self.on_local_process, local_process_index=local_process_index)
        return self._only_if(self.local_process_index == local_process_index, function)

    def print(self, *args, **kwargs):
        if self.is_local_main_process:
            print(*args, **kwargs)

    @property
    def default_device(self) -> torch.device:
        device_type, _ = get_torch_accelerator_backend()
        if device_type == "mps":
            os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        return torch.device(device_type or "cpu")

    def _prepare_backend(
        self, cpu: bool = False, sagemaker_dp=False, backend: str | None = None
    ) -> tuple[str, DistributedType]:
        distributed_type = None
        if sagemaker_dp:
            import smdistributed.dataparallel.torch.torch_smddp  # noqa

            backend = "smddp"
            distributed_type = DistributedType.MULTI_GPU
        elif is_torch_xla_available():
            backend = "xla"
            distributed_type = DistributedType.XLA
        elif _local_rank() != -1 and not cpu:
            device_type, _ = get_torch_accelerator_backend()
            default_backend = get_distributed_backend(device_type)
            if default_backend is not None:
                if device_type == "cuda":
                    distributed_type = DistributedType.MULTI_GPU
                else:
                    distributed_type = DistributedType(f"MULTI_{device_type.upper()}")
                if backend is None:
                    backend = default_backend
                if device_type == "hpu":
                    import habana_frameworks.torch.distributed.hccl  # noqa: F401

        if (
            distributed_type is None
            and cpu
            and (
                _local_rank() != -1
                or get_int_from_env(["PMI_SIZE", "OMPI_COMM_WORLD_SIZE", "MV2_COMM_WORLD_SIZE", "WORLD_SIZE"], 1) > 1
            )
        ):
            distributed_type = DistributedType.MULTI_CPU
            if backend in (None, "mpi") and torch.distributed.is_mpi_available():
                backend = "mpi"
            else:
                backend = "gloo"
        if distributed_type is None:
            distributed_type = DistributedType.NO

        return backend, distributed_type

    def set_device(self):
        # Keeps a device that is already set, such as the one of ACCELERATE_TORCH_DEVICE.
        if self.device is not None:
            return
        if self.distributed_type == DistributedType.NO:
            self.device = torch.device("cpu") if self._cpu else self.default_device
            return
        device = str(self.distributed_type).split(".")[-1].replace("MULTI_", "").lower()
        if device not in ("cpu", "gpu", "mlu", "musa", "npu", "xpu", "xla", "hpu", "sdaa", "neuron", "supa"):
            raise ValueError(
                f"Can't set device for {self.distributed_type} ({device}), verify we should be calling `_set_device()` for it!"
            )
        if device == "xla":
            self.device = xm.xla_device()
            return
        if device == "gpu":
            device = "cuda"
        device_module = torch.get_device_module(device)
        if device in ("hpu", "neuron"):
            self.device = torch.device(device, device_module.current_device())
        else:
            device_index = self.local_process_index % device_module.device_count()
            self.device = torch.device(device, device_index)
            device_module.set_device(self.device)

    def destroy_process_group(self, group=None):
        # The default group of a forked launch belongs to the launcher.
        if self.fork_launched and group is None:
            return
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group(group)

    def __getattr__(self, name: str):
        if name in self._known_attrs:
            raise AttributeError(
                f"`PartialState` object has no attribute `{name}`. "
                "This happens if `PartialState._reset_state()` was called and "
                "an `Accelerator` or `PartialState` was not reinitialized."
            )
        raise AttributeError(f"'PartialState' object has no attribute '{name}'")


class AcceleratorState:
    # The shared attributes of `PartialState`, with the mixed precision and the plugins of the `Accelerator`.
    _shared_state = SharedDict()
    _known_attrs = PartialState._known_attrs + [
        "deepspeed_plugin",
        "fsdp_plugin",
        "megatron_lm_plugin",
        "dynamo_plugin",
    ]

    def __init__(
        self,
        mixed_precision: str | None = None,
        cpu: bool = False,
        dynamo_plugin=None,
        deepspeed_plugin=None,
        fsdp_plugin=None,
        torch_tp_plugin=None,
        megatron_lm_plugin=None,
        parallelism_config=None,
        _from_accelerator: bool = False,
        **kwargs,
    ):
        self.__dict__ = self._shared_state
        if parse_flag_from_env("ACCELERATE_USE_CPU"):
            cpu = True
        if PartialState._shared_state == {}:
            PartialState(cpu, **kwargs)
        self.__dict__.update(PartialState._shared_state)
        self._check_initialized(mixed_precision, cpu)
        if self.initialized:
            return

        self.deepspeed_plugins = None
        self.torch_tp_plugin = torch_tp_plugin
        self.parallelism_config = parallelism_config
        self.device_mesh = None
        if mixed_precision is None:
            mixed_precision = parse_choice_from_env("ACCELERATE_MIXED_PRECISION", "no")
        else:
            mixed_precision = mixed_precision.lower()
        if mixed_precision == "fp8":
            if not is_fp8_available():
                raise ValueError(
                    "Using `fp8` precision requires `transformer_engine` or `torchao` to be installed."
                )
            elif torch.cuda.is_available() and not check_cuda_fp8_capability():
                logger.warning(
                    f"The current device has compute capability of {torch.cuda.get_device_capability()} which is "
                    "insufficient for FP8 mixed precision training (requires a GPU Hopper/Ada Lovelace "
                    "or higher, compute capability of 8.9 or higher). Will use FP16 instead."
                )
                mixed_precision = "fp16"
            elif is_habana_gaudi1():
                logger.warning(
                    "The current HPU device is Gaudi1 which does not support FP8 mixed precision training (requires "
                    "Gaudi2 or higher). Will use BF16 instead."
                )
                mixed_precision = "bf16"

        self.dynamo_plugin = dynamo_plugin
        if not _from_accelerator:
            raise ValueError(
                "Please make sure to properly initialize your accelerator via `accelerator = Accelerator()` "
                "before using any functionality from the `accelerate` library."
            )
        # DeepSpeed does its own mixed precision, except fp8.
        if self.distributed_type == DistributedType.DEEPSPEED and mixed_precision != "fp8":
            self._mixed_precision = "no"
        else:
            self._mixed_precision = mixed_precision
        if self.distributed_type == DistributedType.XLA and is_torch_xla_available(check_is_tpu=True):
            if mixed_precision == "bf16":
                self.downcast_bfloat = bool(os.environ.get("ACCELERATE_DOWNCAST_BF16"))
                os.environ["XLA_USE_BF16"] = str(int(not self.downcast_bfloat))
                os.environ["XLA_DOWNCAST_BF16"] = str(int(self.downcast_bfloat))
        elif _env_true("ACCELERATE_USE_DEEPSPEED") and not cpu:
            self.distributed_type = DistributedType.DEEPSPEED
            if not isinstance(deepspeed_plugin, dict):
                deepspeed_plugin.set_mixed_precision(mixed_precision)
                deepspeed_plugin.select(_from_accelerator_state=True)
            else:
                for plugin in deepspeed_plugin.values():
                    plugin.set_mixed_precision(mixed_precision)
                # the first plugin is the active one
                next(iter(deepspeed_plugin.values())).select(_from_accelerator_state=True)
            self.deepspeed_plugins = deepspeed_plugin
        elif self.distributed_type in _MULTI_DEVICE_TYPES:
            cp_enabled = self.parallelism_config is not None and self.parallelism_config.cp_enabled
            if not _env_true("ACCELERATE_ALLOW_CP_STANDALONE"):
                # torch's context parallelism also shards the model across the device mesh
                if self.parallelism_config and cp_enabled and fsdp_plugin is None:
                    raise ValueError(
                        "`cp_size > 1` specified in the `parallelism_config`, but no `fsdp_plugin` was provided. We need a `fsdp_plugin` to use context parallelism with `cp_backend=torch`, as we also shard the model across the device mesh to save more memory"
                    )
                if cp_enabled and fsdp_plugin.fsdp_version == 1:
                    raise ValueError(
                        "Using `cp_size>1` requires FSDP2, but the provided `fsdp_plugin` is using FSDP1. "
                    )
            if _env_true("ACCELERATE_USE_FSDP") or fsdp_plugin is not None or cp_enabled:
                self.distributed_type = DistributedType.FSDP
                if self._mixed_precision != "no" and fsdp_plugin is not None:
                    fsdp_plugin.set_mixed_precision(self._mixed_precision)
                self.fsdp_plugin = fsdp_plugin
            if _env_true("ACCELERATE_USE_MEGATRON_LM") and self.distributed_type not in [
                DistributedType.MULTI_XPU,
            ]:
                self.distributed_type = DistributedType.MEGATRON_LM
                megatron_lm_plugin.set_mixed_precision(self._mixed_precision)
                self.megatron_lm_plugin = megatron_lm_plugin
        if self.dynamo_plugin.backend != DynamoBackend.NO and self._mixed_precision == "no":
            if self.device.type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = True
            if self.device.type == "musa":
                torch.backends.musa.matmul.allow_tf32 = True
        PartialState._shared_state["distributed_type"] = self.distributed_type

    @property
    def initialized(self) -> bool:
        return self._shared_state != PartialState._shared_state

    def __repr__(self):
        repr = PartialState().__repr__() + f"\nMixed precision type: {self.mixed_precision}\n"
        if self.distributed_type == DistributedType.DEEPSPEED:
            repr += f"ds_config: {self.deepspeed_plugin.deepspeed_config}\n"
        return repr

    def _check_initialized(self, mixed_precision=None, cpu=None):
        if not self.initialized:
            return
        err = "AcceleratorState has already been initialized and cannot be changed, restart your runtime completely and pass `{flag}` to `Accelerator()`."
        if cpu and self.device.type != "cpu":
            raise ValueError(err.format(flag="cpu=True"))
        if (
            mixed_precision is not None
            and mixed_precision != self._mixed_precision
            and self.distributed_type != DistributedType.DEEPSPEED
        ):
            raise ValueError(err.format(flag=f"mixed_precision='{mixed_precision}'"))

    @property
    def mixed_precision(self):
        if self.distributed_type == DistributedType.DEEPSPEED and self._mixed_precision != "fp8":
            config = self.deepspeed_plugin.deepspeed_config
            for precision in ("fp16", "bf16"):
                if config.get(precision, {}).get("enabled", False):
                    return precision
            return "no"
        return self._mixed_precision

    @staticmethod
    def _reset_state(reset_partial_state: bool = False):
        AcceleratorState._shared_state.clear()
        if reset_partial_state:
            PartialState._reset_state()

    def destroy_process_group(self, group=None):
        PartialState().destroy_process_group(group)

    @property
    def fork_launched(self):
        return PartialState().fork_launched

    @property
    def use_distributed(self):
        return PartialState().use_distributed

    @property
    def is_fsdp2(self) -> bool:
        return self.distributed_type == DistributedType.FSDP and self.fsdp_plugin.fsdp_version == 2

    @property
    def is_last_process(self) -> bool:
        return PartialState().is_last_process

    @property
    def is_main_process(self) -> bool:
        return PartialState().is_main_process

    @property
    def is_local_main_process(self) -> bool:
        return PartialState().is_local_main_process

    def wait_for_everyone(self):
        PartialState().wait_for_everyone()

    @contextmanager
    def split_between_processes(self, inputs: list | tuple | dict | torch.Tensor, apply_padding: bool = False):
        with PartialState().split_between_processes(inputs, apply_padding=apply_padding) as inputs:
            yield inputs

    @contextmanager
    def main_process_first(self):
        with PartialState().main_process_first():
            yield

    @contextmanager
    def local_main_process_first(self):
        with PartialState().local_main_process_first():
            yield

    @property
    def deepspeed_plugin(self):
        # the selected plugin, or None without DeepSpeed
        if self.distributed_type != DistributedType.DEEPSPEED:
            return None
        from accelerate.utils.deepspeed import get_active_deepspeed_plugin

        return get_active_deepspeed_plugin(self)

    @deepspeed_required
    def get_deepspeed_plugin(self, name: str):
        return self.deepspeed_plugins[name]

    @deepspeed_required
    def select_deepspeed_plugin(self, name: str | None = None):
        for key, plugin in self.deepspeed_plugins.items():
            if key != name:
                plugin._unselect()
        self.deepspeed_plugins[name].select(_from_accelerator_state=True)

    def print(self, *args, **kwargs):
        PartialState().print(*args, **kwargs)

    def __getattr__(self, name: str):
        if name in self._known_attrs:
            raise AttributeError(
                f"`AcceleratorState` object has no attribute `{name}`. "
                "This happens if `AcceleratorState._reset_state()` was called and "
                "an `Accelerator` or `PartialState` was not reinitialized."
            )
        raise AttributeError(f"'AcceleratorState' object has no attribute '{name}'")


class GradientState:
    # Shared attributes: `sync_gradients`, whether the optimizer steps on this batch, and `plugin_kwargs`,
    # the non-default arguments of the GradientAccumulationPlugin. Dataloaders are held by weak reference.
    _shared_state = SharedDict()

    def __init__(self, gradient_accumulation_plugin: GradientAccumulationPlugin | None = None):
        self.__dict__ = self._shared_state
        plugin_kwargs = {} if gradient_accumulation_plugin is None else gradient_accumulation_plugin.to_kwargs()
        if not self.initialized:
            self.sync_gradients = True
            self._dataloader_references_ref = [None]
            self.plugin_kwargs = plugin_kwargs
            self._is_xla_gradients_synced = False
        elif gradient_accumulation_plugin is not None:
            self.plugin_kwargs = plugin_kwargs

    @property
    def num_steps(self) -> int:
        return self.plugin_kwargs.get("num_steps", 1)

    @property
    def adjust_scheduler(self) -> bool:
        return self.plugin_kwargs.get("adjust_scheduler", False)

    @property
    def sync_with_dataloader(self) -> bool:
        return self.plugin_kwargs.get("sync_with_dataloader", True)

    @property
    def initialized(self) -> bool:
        return GradientState._shared_state != {}

    @property
    def end_of_dataloader(self) -> bool:
        return self.in_dataloader and self.active_dataloader.end_of_dataloader

    @property
    def remainder(self) -> int:
        # number of extra samples the dataloader added, -1 outside of a dataloader
        return self.active_dataloader.remainder if self.in_dataloader else -1

    def __repr__(self):
        return (
            f"Sync Gradients: {self.sync_gradients}\n"
            f"At end of current dataloader: {self.end_of_dataloader}\n"
            f"Extra samples added: {self.remainder}\n"
            f"Gradient accumulation plugin: {self.plugin_kwargs}\n"
        )

    @property
    def is_xla_gradients_synced(self):
        # FSDP on XLA has no gradient accumulation to wait for.
        if parse_flag_from_env("ACCELERATE_USE_FSDP", default=False):
            return True
        return self._is_xla_gradients_synced

    @is_xla_gradients_synced.setter
    def is_xla_gradients_synced(self, is_synced):
        self._is_xla_gradients_synced = is_synced

    def _set_sync_gradients(self, sync_gradients):
        self.sync_gradients = sync_gradients
        if (
            self.sync_gradients
            and is_torch_xla_available(check_is_tpu=True)
            and PartialState().distributed_type == DistributedType.XLA
        ):
            xm.mark_step()

    def _add_dataloader(self, dataloader):
        self.dataloader_references += [dataloader]

    def _remove_dataloader(self, dataloader):
        self.dataloader_references = [ref for ref in self.dataloader_references if ref != dataloader]

    @property
    def active_dataloader(self):
        return self.dataloader_references[-1]

    @property
    def dataloader_references(self):
        # The first entry is always None, standing for "not in a dataloader".
        return [ref if ref is None else ref() for ref in self._dataloader_references_ref]

    @dataloader_references.setter
    def dataloader_references(self, references):
        self._dataloader_references_ref = [
            dataloader if dataloader is None else weakref.ref(dataloader) for dataloader in references
        ]

    @property
    def in_dataloader(self) -> bool:
        return self.active_dataloader is not None

    @staticmethod
    def _reset_state():
        GradientState._shared_state.clear()
