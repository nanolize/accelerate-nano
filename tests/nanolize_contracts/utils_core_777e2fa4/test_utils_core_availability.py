# Copyright 2026 The HuggingFace Team. All rights reserved.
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

"""Availability probes of ``accelerate.utils``: optional packages, accelerator back ends and the
precision checks. Every expectation is derived from what is installed where the test runs, so the
file passes with and without an accelerator."""

import functools
import os
import pkgutil

import pytest
import torch

import accelerate.test_utils.testing as testing
import accelerate.utils as utils
import accelerate.utils.imports as imports
from accelerate.utils import (
    get_torch_accelerator_backend,
    is_bf16_available,
    is_bnb_available,
    is_comet_ml_available,
    is_cuda_available,
    is_datasets_available,
    is_dvclive_available,
    is_fp16_available,
    is_hpu_available,
    is_import_timer_available,
    is_mps_available,
    is_pytest_available,
    is_rocm_available,
    is_tensorboard_available,
    is_torch_version,
    is_torch_xla_available,
    is_torchdata_stateful_dataloader_available,
    is_xpu_available,
)
from accelerate.utils.imports import is_deepspeed_available, is_transformers_available
from accelerate.utils.versions import compare_versions


NVML_CHECK = "PYTORCH_NVML_BASED_CUDA_CHECK"


@functools.lru_cache(maxsize=None)
def top_level_modules():
    return frozenset(module.name for module in pkgutil.iter_modules())


def installed(name):
    """Whether a top-level module of that name can be found, without importing it."""
    return name in top_level_modules()


def build_accelerator_type():
    """The accelerator this build of torch was made for, or None for a CPU-only build."""
    try:
        device = torch.accelerator.current_accelerator()
    except RuntimeError:
        return None
    return None if device is None else device.type


# ---------------------------------------------------------------------------
# optional packages
# ---------------------------------------------------------------------------


def test_pytest_is_available_while_pytest_runs():
    assert is_pytest_available() is True
    assert is_pytest_available() is True


@pytest.mark.parametrize(
    "probe, modules",
    [
        (is_comet_ml_available, ("comet_ml",)),
        (is_import_timer_available, ("import_timer",)),
        (is_datasets_available, ("datasets",)),
        (is_dvclive_available, ("dvclive",)),
        (is_tensorboard_available, ("tensorboard", "tensorboardX")),
        (is_transformers_available, ("transformers",)),
        (is_deepspeed_available, ("deepspeed",)),
        (is_bnb_available, ("bitsandbytes",)),
    ],
    ids=["comet_ml", "import_timer", "datasets", "dvclive", "tensorboard", "transformers", "deepspeed", "bnb"],
)
def test_package_probe_follows_what_is_installed(probe, modules):
    expected = any(installed(module) for module in modules)
    result = probe()
    if expected:
        assert result is True
    else:
        assert not result
    # Asking again gives the same answer.
    assert bool(probe()) is expected


def test_bnb_min_version_on_both_sides_of_the_installed_version():
    if not installed("bitsandbytes"):
        assert not is_bnb_available()
        assert not is_bnb_available(min_version="0.0.1")
        assert not is_bnb_available(min_version="99999.0")
        return
    assert is_bnb_available() is True
    assert is_bnb_available(min_version=None) is True
    assert is_bnb_available(min_version="0.0.1") is True
    assert is_bnb_available("0.0.1") is True
    assert is_bnb_available(min_version="99999.0") is False
    for minimum in ("0.37.2", "0.39.0", "0.43.0"):
        assert is_bnb_available(min_version=minimum) == compare_versions("bitsandbytes", ">=", minimum)


def test_torchdata_stateful_dataloader_needs_torchdata_0_8_0():
    result = is_torchdata_stateful_dataloader_available()
    if not installed("torchdata"):
        assert result is False
    else:
        assert isinstance(result, bool)
        assert result == compare_versions("torchdata", ">=", "0.8.0")
    assert is_torchdata_stateful_dataloader_available() == result


# ---------------------------------------------------------------------------
# accelerator back ends
# ---------------------------------------------------------------------------


def test_cuda_probe_agrees_with_torch():
    result = is_cuda_available()
    assert isinstance(result, bool)
    assert result == torch.cuda.is_available()
    assert is_cuda_available() == result


def test_cuda_probe_leaves_the_nvml_variable_unset(monkeypatch):
    monkeypatch.delenv(NVML_CHECK, raising=False)
    before = dict(os.environ)
    is_cuda_available()
    assert NVML_CHECK not in os.environ
    assert dict(os.environ) == before


def test_cuda_probe_restores_a_preexisting_nvml_variable(monkeypatch):
    monkeypatch.setenv(NVML_CHECK, "0")
    first = is_cuda_available()
    assert os.environ[NVML_CHECK] == "0"
    second = is_cuda_available()
    assert os.environ[NVML_CHECK] == "0"
    assert first == second


def test_rocm_probe_needs_a_rocm_build_and_a_device():
    result = is_rocm_available()
    assert isinstance(result, bool)
    assert result == (torch.version.hip is not None and torch.cuda.is_available())
    if torch.version.hip is None:
        assert result is False


def test_mps_probe_min_version():
    # No torch is as new as this, whatever the machine has.
    assert is_mps_available(min_version="99999.0") is False
    assert is_mps_available("99999.0") is False
    default = is_mps_available()
    assert isinstance(default, bool)
    if is_torch_version(">=", "1.12"):
        assert default == (torch.backends.mps.is_available() and torch.backends.mps.is_built())
    assert is_mps_available(min_version="1.12") == default
    assert is_mps_available(min_version="0.0.1") == default


@pytest.mark.parametrize("module", [utils, testing], ids=["utils", "test_utils.testing"])
def test_xpu_probe(module):
    probe = module.is_xpu_available
    result = probe()
    assert isinstance(result, bool)
    if is_torch_version("<=", "2.6"):
        assert result is False
        assert probe(check_device=True) is False
    else:
        expected = hasattr(torch, "xpu") and torch.xpu.is_available()
        assert result == expected
        assert probe(check_device=False) == expected
        assert probe(check_device=True) == expected
    assert probe() == result
    assert is_xpu_available() == result


@pytest.mark.parametrize("module", [utils, imports, testing], ids=["utils", "utils.imports", "test_utils.testing"])
def test_hpu_probe(module):
    probe = module.is_hpu_available
    result = probe()
    assert isinstance(result, bool)
    if not installed("habana_frameworks"):
        assert result is False
        assert probe(init_hccl=False) is False
        assert probe(init_hccl=True) is False
        assert probe(True) is False
    assert probe() == result
    assert is_hpu_available() == result


def test_torch_xla_probe_rejects_both_checks_at_once():
    with pytest.raises(AssertionError, match="The check_is_tpu and check_is_gpu cannot both be true."):
        is_torch_xla_available(check_is_tpu=True, check_is_gpu=True)
    with pytest.raises(AssertionError, match="cannot both be true"):
        is_torch_xla_available(True, True)
    # The refusal is not remembered as an answer: the next call with valid arguments works.
    assert isinstance(is_torch_xla_available(), bool)
    with pytest.raises(AssertionError):
        is_torch_xla_available(check_is_tpu=True, check_is_gpu=True)


def test_torch_xla_probe_without_torch_xla():
    result = is_torch_xla_available()
    assert isinstance(result, bool)
    if not installed("torch_xla"):
        assert result is False
        assert is_torch_xla_available(check_is_tpu=True) is False
        assert is_torch_xla_available(check_is_gpu=True) is False
        assert is_torch_xla_available(False, False) is False
        assert is_torch_xla_available(check_is_tpu=False, check_is_gpu=False) is False
    assert is_torch_xla_available() == result


def test_accelerator_backend_without_availability_check():
    result = get_torch_accelerator_backend(check_available=False)
    assert isinstance(result, tuple)
    assert len(result) == 2
    device_type, module = result
    accelerator = build_accelerator_type()
    if accelerator is not None:
        assert device_type == accelerator
        if accelerator in {"cuda", "mps", "xpu"}:
            assert module.__name__ == torch.get_device_module(accelerator).__name__
    elif not installed("habana_frameworks") and not installed("torch_neuronx"):
        assert device_type is None
        assert module is None
    else:
        assert device_type in (None, "hpu", "neuron")
    assert get_torch_accelerator_backend(False) == result


def test_accelerator_backend_with_availability_check():
    result = get_torch_accelerator_backend()
    assert isinstance(result, tuple)
    assert len(result) == 2
    device_type, module = result
    unchecked_type, unchecked_module = get_torch_accelerator_backend(check_available=False)
    if device_type is None:
        assert module is None
    else:
        assert isinstance(device_type, str)
        assert device_type == unchecked_type
        assert module.__name__ == unchecked_module.__name__
    accelerator = build_accelerator_type()
    if accelerator == "cuda":
        assert (device_type == "cuda") == is_cuda_available()
    if accelerator is None and not installed("habana_frameworks") and not installed("torch_neuronx"):
        assert result == (None, None)
    # The check is the default.
    assert get_torch_accelerator_backend(check_available=True) == result
    assert get_torch_accelerator_backend(True) == result


# ---------------------------------------------------------------------------
# precision checks
# ---------------------------------------------------------------------------


def test_fp16_is_available_without_a_gaudi_device():
    result = is_fp16_available()
    assert isinstance(result, bool)
    if not is_hpu_available():
        assert result is True
    assert is_fp16_available() == result


def test_bf16_probe_follows_the_backend():
    result = is_bf16_available()
    assert isinstance(result, bool)
    device_type, module = get_torch_accelerator_backend()
    on_tpu = is_torch_xla_available(check_is_tpu=True)
    if not on_tpu:
        if device_type is None:
            # Without an accelerator bf16 runs on the processor.
            assert result is True
        elif device_type == "cuda":
            assert result == torch.cuda.is_bf16_supported()
        # ignore_tpu only matters on a TPU.
        assert is_bf16_available(ignore_tpu=True) == result
        assert is_bf16_available(ignore_tpu=False) == result
        assert is_bf16_available(True) == result
    else:
        assert result is True
        assert is_bf16_available(ignore_tpu=True) is False
