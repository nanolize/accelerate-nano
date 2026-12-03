# Copyright 2022 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0; see the LICENSE file of the repository.

import importlib
import importlib.metadata
import os
import sys
import warnings
from functools import lru_cache, wraps

import torch

from .constants import TORCH_DISTRIBUTED_BACKENDS
from .environment import parse_flag_from_env, patch_environment, str_to_bool
from .versions import compare_versions, is_torch_version


# Setting USE_TORCH_XLA to 0 runs a native torch job where torch_xla is installed.
USE_TORCH_XLA = parse_flag_from_env("USE_TORCH_XLA", default=True)

_torch_xla_available = False
if USE_TORCH_XLA:
    try:
        import torch_xla.core.xla_model as xm  # noqa: F401
        import torch_xla.runtime

        _torch_xla_available = True
    except ImportError:
        pass

_tpu_available = _torch_xla_available

# Cached because the underlying call is slow.
_torch_distributed_available = torch.distributed.is_available()


def _is_package_available(pkg_name, metadata_name=None):
    # Asking for the metadata tells an installed library from a directory that merely has its name.
    if importlib.util.find_spec(pkg_name) is not None:
        try:
            importlib.metadata.metadata(metadata_name or pkg_name)
            return True
        except importlib.metadata.PackageNotFoundError:
            return False


def _has_min_version(pkg_name, operation, version):
    return bool(_is_package_available(pkg_name)) and compare_versions(pkg_name, operation, version)


def is_torch_distributed_available() -> bool:
    return _torch_distributed_available


def is_xccl_available():
    return is_torch_version(">=", "2.7.0") and torch.distributed.distributed_c10d.is_xccl_available()


def is_import_timer_available():
    return _is_package_available("import_timer")


def is_pynvml_available():
    return _is_package_available("pynvml") or _is_package_available("pynvml", "nvidia-ml-py")


def is_amdsmi_available():
    return _is_package_available("amdsmi")


def is_rocm_available():
    return torch.version.hip is not None and torch.cuda.is_available()


def is_pytest_available():
    return _is_package_available("pytest")


def is_schedulefree_available():
    return _is_package_available("schedulefree")


def is_transformer_engine_available():
    if is_hpu_available():
        return _is_package_available("intel_transformer_engine", "intel-transformer-engine")
    return _is_package_available("transformer_engine", "transformer-engine")


def is_transformer_engine_mxfp8_available():
    if _is_package_available("transformer_engine", "transformer-engine"):
        from transformer_engine.pytorch.fp8 import check_mxfp8_support

        return check_mxfp8_support()[0]
    return False


def is_lomo_available():
    return _is_package_available("lomo_optim")


def is_cuda_available():
    # The NVML based check leaves CUDA uninitialized.
    with patch_environment(PYTORCH_NVML_BASED_CUDA_CHECK="1"):
        return torch.cuda.is_available()


@lru_cache
def is_torch_xla_available(check_is_tpu=False, check_is_gpu=False):
    assert not (check_is_tpu and check_is_gpu), "The check_is_tpu and check_is_gpu cannot both be true."

    if not _torch_xla_available:
        return False
    if check_is_gpu:
        return torch_xla.runtime.device_type() in ["GPU", "CUDA"]
    if check_is_tpu:
        return torch_xla.runtime.device_type() == "TPU"
    return True


def is_torchao_available():
    return _has_min_version("torchao", ">=", "0.6.1")


def is_deepspeed_available():
    return _is_package_available("deepspeed")


def is_bf16_available(ignore_tpu=False):
    if is_torch_xla_available(check_is_tpu=True):
        return not ignore_tpu
    device_type, device_module = get_torch_accelerator_backend()
    if device_type == "mps":
        return torch.backends.mps.is_macos_or_newer(14, 0)
    if device_type is not None and hasattr(device_module, "is_bf16_supported"):
        return device_module.is_bf16_supported()
    return True


def is_fp16_available():
    return not is_habana_gaudi1()


def is_fp8_available():
    return is_transformer_engine_available() or is_torchao_available()


def is_4bit_bnb_available():
    return _has_min_version("bitsandbytes", ">=", "0.39.0")


def is_8bit_bnb_available():
    return _has_min_version("bitsandbytes", ">=", "0.37.2")


def is_bnb_available(min_version=None):
    package_exists = _is_package_available("bitsandbytes")
    if package_exists and min_version is not None:
        return compare_versions("bitsandbytes", ">=", min_version)
    return package_exists


def is_bitsandbytes_multi_backend_available():
    if not is_bnb_available():
        return False
    import bitsandbytes as bnb

    return "multi_backend" in getattr(bnb, "features", set())


def is_torchvision_available():
    return _is_package_available("torchvision")


def is_megatron_lm_available():
    if str_to_bool(os.environ.get("ACCELERATE_USE_MEGATRON_LM", "False")) == 1:
        if importlib.util.find_spec("megatron") is not None:
            try:
                if compare_versions("megatron-core", ">=", "0.8.0"):
                    return importlib.util.find_spec(".training", "megatron")
            except Exception as e:
                warnings.warn(f"Parse Megatron version failed. Exception:{e}")
                return False


def is_transformers_available():
    return _is_package_available("transformers")


def is_datasets_available():
    return _is_package_available("datasets")


def is_peft_available():
    return _is_package_available("peft")


def is_timm_available():
    return _is_package_available("timm")


def is_triton_available():
    if is_xpu_available():
        return _is_package_available("triton", "triton-xpu")
    return _is_package_available("triton")


def is_aim_available():
    return _has_min_version("aim", "<", "4.0.0")


def is_tensorboard_available():
    return _is_package_available("tensorboard") or _is_package_available("tensorboardX")


def is_wandb_available():
    return _is_package_available("wandb")


def is_comet_ml_available():
    return _is_package_available("comet_ml")


def is_swanlab_available():
    return _is_package_available("swanlab")


def is_trackio_available():
    return sys.version_info >= (3, 10) and _is_package_available("trackio")


def is_boto3_available():
    return _is_package_available("boto3")


def is_rich_available():
    if _is_package_available("rich"):
        return parse_flag_from_env("ACCELERATE_ENABLE_RICH", False)
    return False


def is_sagemaker_available():
    return _is_package_available("sagemaker")


def is_tqdm_available():
    return _is_package_available("tqdm")


def is_clearml_available():
    return _is_package_available("clearml")


def is_pandas_available():
    return _is_package_available("pandas")


def is_matplotlib_available():
    return _is_package_available("matplotlib")


def is_mlflow_available():
    return bool(_is_package_available("mlflow") or _is_package_available("mlflow", "mlflow-skinny"))


def is_mps_available(min_version="1.12"):
    return is_torch_version(">=", min_version) and torch.backends.mps.is_available() and torch.backends.mps.is_built()


def _device_available(name, check_device):
    # `device_count` raises RuntimeError when no device of this kind is present.
    if check_device:
        try:
            getattr(torch, name).device_count()
            return getattr(torch, name).is_available()
        except RuntimeError:
            return False
    return hasattr(torch, name) and getattr(torch, name).is_available()


@lru_cache
def is_mlu_available(check_device=False):
    if importlib.util.find_spec("torch_mlu") is None:
        return False

    import torch_mlu  # noqa: F401

    # The CNDEV based check leaves MLU uninitialized.
    with patch_environment(PYTORCH_CNDEV_BASED_MLU_CHECK="1"):
        return torch.mlu.is_available()


@lru_cache
def is_musa_available(check_device=False):
    if importlib.util.find_spec("torch_musa") is None:
        return False

    import torch_musa  # noqa: F401

    return _device_available("musa", check_device)


@lru_cache
def is_npu_available(check_device=False):
    if importlib.util.find_spec("torch_npu") is None:
        return False

    # The import itself can fail, e.g. in a CPU-only container.
    try:
        import torch_npu  # noqa: F401
    except Exception:
        return False

    return _device_available("npu", check_device)


@lru_cache
def is_sdaa_available(check_device=False):
    if importlib.util.find_spec("torch_sdaa") is None:
        return False

    import torch_sdaa  # noqa: F401

    return _device_available("sdaa", check_device)


@lru_cache
def is_hpu_available(init_hccl=False):
    if (
        importlib.util.find_spec("habana_frameworks") is None
        or importlib.util.find_spec("habana_frameworks.torch") is None
    ):
        return False

    import habana_frameworks.torch  # noqa: F401

    if init_hccl:
        import habana_frameworks.torch.distributed.hccl as hccl  # noqa: F401

    return hasattr(torch, "hpu") and torch.hpu.is_available()


def is_habana_gaudi1():
    if is_hpu_available():
        import habana_frameworks.torch.utils.experimental as htexp  # noqa: F401

        if htexp._get_device_type() == htexp.synDeviceType.synDeviceGaudi:
            return True

    return False


@lru_cache
def is_xpu_available(check_device=False):
    if is_torch_version("<=", "2.6"):
        return False
    return _device_available("xpu", check_device)


@lru_cache
def is_neuron_available(check_device=False):
    if importlib.util.find_spec("torch_neuronx") is None:
        return False

    if check_device:
        try:
            import torch_neuronx  # noqa: F401

            torch.neuron.device_count()
            return torch.neuron.is_available()
        except RuntimeError:
            return False

    return hasattr(torch, "neuron") and torch.neuron.is_available()


def get_current_accelerator():
    try:
        return torch.accelerator.current_accelerator()
    except RuntimeError as error:
        # torch 2.6 raises on CPU-only builds where later versions return None.
        if "Cannot access accelerator device when none is available" not in str(error):
            raise
        return None


@lru_cache
def is_supa_available(check_device=False):
    device = get_current_accelerator()
    if device is None or device.type != "supa":
        return False
    if check_device:
        try:
            torch.accelerator.device_count()
            return torch.accelerator.is_available()
        except RuntimeError:
            return False
    return torch.accelerator.is_available()


def get_torch_accelerator_backend(check_available: bool = True):
    # Returns (device type, module with its device API), or (None, None) without an accelerator.
    # `check_available=False` finds the backend without probing devices, e.g. before forking.
    device = get_current_accelerator()
    if device is not None:
        # The helpers avoid initializing device runtimes where they can (NVML for CUDA, CNDEV for MLU).
        availability_checks = {
            "cuda": is_cuda_available,
            "mps": is_mps_available,
            "mlu": is_mlu_available,
            "sdaa": is_sdaa_available,
            "musa": is_musa_available,
            "npu": is_npu_available,
            "hpu": is_hpu_available,
            "xpu": is_xpu_available,
            "neuron": is_neuron_available,
            "supa": is_supa_available,
        }
        if not check_available or availability_checks.get(device.type, torch.accelerator.is_available)():
            if device.type in availability_checks and device.type != "supa":
                return device.type, torch.get_device_module(device.type)
            return device.type, torch.accelerator
    # These two may need their own registration before torch sees them.
    if is_hpu_available():
        return "hpu", torch.hpu
    if is_neuron_available():
        return "neuron", torch.neuron
    return None, None


def get_distributed_backend(device_type: str | None) -> str | None:
    if device_type == "xpu" and not is_xccl_available():
        return None
    return TORCH_DISTRIBUTED_BACKENDS.get(device_type)


def is_dvclive_available():
    return _is_package_available("dvclive")


def is_torchdata_available():
    return _is_package_available("torchdata")


def is_torchdata_stateful_dataloader_available():
    return _has_min_version("torchdata", ">=", "0.8.0")


def torchao_required(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        if not is_torchao_available():
            raise ImportError(
                "`torchao` is not available, please install it before calling this function via `pip install torchao`."
            )
        return func(*args, **kwargs)

    return wrapper


def deepspeed_required(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        from accelerate.state import AcceleratorState
        from accelerate.utils.dataclasses import DistributedType

        if AcceleratorState._shared_state != {} and AcceleratorState().distributed_type != DistributedType.DEEPSPEED:
            raise ValueError(
                "DeepSpeed is not enabled, please make sure that an `Accelerator` is configured for `deepspeed` "
                "before calling this function."
            )
        return func(*args, **kwargs)

    return wrapper


def is_numpy_available(min_version="1.25.0"):
    return compare_versions("numpy", ">=", min_version)
