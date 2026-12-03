# Copyright 2022 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0; see the LICENSE file of the repository.

import logging
import math
import os
import platform
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache, wraps
from shutil import which
from typing import Optional, Union

import torch
from packaging.version import parse


logger = logging.getLogger(__name__)


def convert_dict_to_env_variables(current_env: dict):
    valid_env_items = []
    for key, value in current_env.items():
        if key and value and not any(char in key + value for char in ";\n<> "):
            valid_env_items.append(f"{key}={value}\n")
        else:
            logger.warning(f"WARNING: Skipping {key}={value} as it contains forbidden characters or missing values.")
    return valid_env_items


def str_to_bool(value, to_bool: bool = False) -> Union[int, bool]:
    value = value.lower()
    if value in ("y", "yes", "t", "true", "on", "1"):
        return True if to_bool else 1
    if value in ("n", "no", "f", "false", "off", "0"):
        return False if to_bool else 0
    raise ValueError(f"invalid truth value {value}")


def get_physical_cpu_count() -> int:
    import psutil

    return psutil.cpu_count(logical=False) or psutil.cpu_count(logical=True) or 1


def get_int_from_env(env_keys, default):
    for key in env_keys:
        value = int(os.environ.get(key, -1))
        if value >= 0:
            return value
    return default


def parse_flag_from_env(key, default=False):
    return str_to_bool(os.environ.get(key, str(default))) == 1


def parse_choice_from_env(key, default="no"):
    return os.environ.get(key, str(default))


def are_libraries_initialized(*library_names: str) -> list[str]:
    return [name for name in library_names if name in sys.modules]


def get_current_device_type() -> tuple[str, str]:
    # (device type, name of the distributed type a launcher would use), found without probing device availability.
    from .imports import get_distributed_backend, get_torch_accelerator_backend

    device_type, _ = get_torch_accelerator_backend(check_available=False)
    if device_type is None:
        return "cpu", "NO"
    if get_distributed_backend(device_type) is None:
        return device_type, "NO"
    return device_type, "MULTI_GPU" if device_type == "cuda" else f"MULTI_{device_type.upper()}"


def _nvidia_smi():
    command = "nvidia-smi"
    if platform.system() == "Windows":
        command = which("nvidia-smi")
        if command is None:
            command = f"{os.environ['systemdrive']}\\Program Files\\NVIDIA Corporation\\NVSMI\\nvidia-smi.exe"
    return command


def _query_gpu(fields: str) -> list[str]:
    output = subprocess.check_output(
        [_nvidia_smi(), f"--query-gpu={fields}", "--format=csv,noheader"], universal_newlines=True
    )
    return output.strip().split(os.linesep)


def get_gpu_info():
    # nvidia-smi is used rather than torch so that CUDA stays uninitialized.
    gpus = _query_gpu("count,name")
    return [gpu.split(",")[1].strip() for gpu in gpus], len(gpus)


def get_driver_version():
    return _query_gpu("driver_version")[0]


def check_cuda_p2p_ib_support():
    # False only for several RTX 40 consumer cards on a driver older than 550.40.07.
    try:
        device_names, device_count = get_gpu_info()
        if device_count > 1 and any("RTX 40" in name for name in device_names):
            return parse(get_driver_version()) >= parse("550.40.07")
    except Exception:
        pass
    return True


@lru_cache
def check_cuda_fp8_capability():
    try:
        compute_capability = tuple(map(int, _query_gpu("compute_capability")[0].split(".")))
    except Exception:
        compute_capability = torch.cuda.get_device_capability()
    return compute_capability >= (8, 9)


@dataclass
class CPUInformation:
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    local_world_size: int = 1


def get_cpu_distributed_information() -> CPUInformation:
    return CPUInformation(
        rank=get_int_from_env(["RANK", "PMI_RANK", "OMPI_COMM_WORLD_RANK", "MV2_COMM_WORLD_RANK"], 0),
        world_size=get_int_from_env(["WORLD_SIZE", "PMI_SIZE", "OMPI_COMM_WORLD_SIZE", "MV2_COMM_WORLD_SIZE"], 1),
        local_rank=get_int_from_env(
            ["LOCAL_RANK", "MPI_LOCALRANKID", "OMPI_COMM_WORLD_LOCAL_RANK", "MV2_COMM_WORLD_LOCAL_RANK"], 0
        ),
        local_world_size=get_int_from_env(
            ["LOCAL_WORLD_SIZE", "MPI_LOCALNRANKS", "OMPI_COMM_WORLD_LOCAL_SIZE", "MV2_COMM_WORLD_LOCAL_SIZE"], 1
        ),
    )


def _parse_cpu_list(cpu_list_str: str) -> list[int]:
    # sysfs cpulist syntax, e.g. "0-7,16-23"
    cpus = []
    for part in cpu_list_str.split(","):
        part = part.strip()
        if "-" in part:
            start, end = part.split("-")
            cpus.extend(range(int(start), int(end) + 1))
        elif part:
            cpus.append(int(part))
    return cpus


def override_numa_affinity(local_process_index: int, verbose: Optional[bool] = None) -> None:
    if verbose is None:
        verbose = parse_flag_from_env("ACCELERATE_DEBUG_MODE", False)
    if not torch.cuda.is_available():
        return
    from accelerate.utils import is_amdsmi_available, is_pynvml_available, is_rocm_available

    if is_rocm_available():
        if not is_amdsmi_available():
            raise ImportError(
                "To set CPU affinity on ROCm GPUs the `amdsmi` package must be available. "
                "It ships with ROCm; ensure the ROCm Python bindings are on PYTHONPATH."
            )
        import amdsmi

        amdsmi.amdsmi_init()
        try:
            handle = amdsmi.amdsmi_get_processor_handles()[local_process_index]
            numa_node = amdsmi.amdsmi_topo_get_numa_node_number(handle)
            if numa_node is None or numa_node < 0:
                affinity_to_set = list(os.sched_getaffinity(0))
            else:
                with open(f"/sys/devices/system/node/node{numa_node}/cpulist") as f:
                    affinity_to_set = _parse_cpu_list(f.read().strip())
        finally:
            amdsmi.amdsmi_shut_down()
    else:
        if not is_pynvml_available():
            raise ImportError(
                "To set CPU affinity on CUDA GPUs the `nvidia-ml-py` package must be available. (`pip install nvidia-ml-py`)"
            )
        import pynvml as nvml

        nvml.nvmlInit()
        handle = nvml.nvmlDeviceGetHandleByIndex(local_process_index)
        # nvml gives the mask as 64-bit words, lowest cores first
        words = nvml.nvmlDeviceGetCpuAffinity(handle, math.ceil(os.cpu_count() / 64))
        affinity_to_set = [64 * i + bit for i, word in enumerate(words) for bit in range(64) if word >> bit & 1]

    os.sched_setaffinity(0, affinity_to_set)
    if verbose:
        cpu_cores = os.sched_getaffinity(0)
        logger.info(f"Assigning {len(cpu_cores)} cpu cores to process {local_process_index}: {cpu_cores}")


@lru_cache
def set_numa_affinity(local_process_index: int, verbose: Optional[bool] = None) -> None:
    override_numa_affinity(local_process_index=local_process_index, verbose=verbose)


@contextmanager
def clear_environment():
    saved = os.environ.copy()
    os.environ.clear()
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


@contextmanager
def patch_environment(**kwargs):
    # Keys are upper-cased and values converted to `str`.
    previous = {}
    for key, value in kwargs.items():
        key = key.upper()
        previous[key] = os.environ.get(key)
        os.environ[key] = str(value)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextmanager
def _restore_accelerate_env():
    saved = {k: v for k, v in os.environ.items() if k.startswith("ACCELERATE_")}
    try:
        yield
    finally:
        for key in [k for k in os.environ if k.startswith("ACCELERATE_")]:
            if key in saved:
                os.environ[key] = saved[key]
            else:
                del os.environ[key]


def purge_accelerate_environment(func_or_cls):
    # On a class, wraps every `test*` method, of subclasses too.
    def wrap_function(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            with _restore_accelerate_env():
                return func(*args, **kwargs)

        wrapper._accelerate_is_purged_environment_wrapped = True
        return wrapper

    if not isinstance(func_or_cls, type):
        return wrap_function(func_or_cls)

    def wrap_test_methods(cls):
        for name in dir(cls):
            if name.startswith("test"):
                method = getattr(cls, name)
                if callable(method) and not hasattr(method, "_accelerate_is_purged_environment_wrapped"):
                    setattr(cls, name, wrap_function(method))
        return cls

    wrap_test_methods(func_or_cls)
    func_or_cls.__init_subclass__ = classmethod(lambda cls, **kw: wrap_test_methods(cls))
    return func_or_cls
