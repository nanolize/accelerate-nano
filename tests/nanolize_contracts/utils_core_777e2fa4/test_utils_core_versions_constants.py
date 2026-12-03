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

"""Version comparison (compare_versions, is_torch_version) and the public constants of
``accelerate.utils.constants``."""

import pytest
import torch
from packaging.version import Version, parse

from accelerate.utils import is_torch_version
from accelerate.utils.constants import (
    BETA_SP_AVAILABLE_DEEPSPEED_VERSION,
    BETA_TP_AVAILABLE_TRANSFORMERS_VERSION,
    FSDP2_STATE_DICT_TYPE,
    FSDP_AUTO_WRAP_POLICY,
    FSDP_BACKWARD_PREFETCH,
    FSDP_SHARDING_STRATEGY,
    FSDP_STATE_DICT_TYPE,
    SUPPORTED_PYTORCH_LAYERS_FOR_UPCASTING,
)
from accelerate.utils.versions import compare_versions


OPERATIONS = [">", ">=", "==", "!=", "<=", "<"]


# ---------------------------------------------------------------------------
# compare_versions with a Version object
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "operation, lower, equal, higher",
    [
        (">", True, False, False),
        (">=", True, True, False),
        ("==", False, True, False),
        ("!=", True, False, True),
        ("<=", False, True, True),
        ("<", False, False, True),
    ],
)
def test_compare_versions_each_operation_on_both_sides_of_the_requirement(operation, lower, equal, higher):
    version = Version("1.2.3")
    assert compare_versions(version, operation, "1.2.2") is lower
    assert compare_versions(version, operation, "1.2.3") is equal
    assert compare_versions(version, operation, "1.2.4") is higher


def test_compare_versions_compares_release_numbers_not_text():
    assert compare_versions(parse("1.10.0"), ">", "1.9.0") is True
    assert compare_versions(parse("1.10.0"), "<", "1.9.0") is False
    assert compare_versions(parse("0.39.0"), ">=", "0.37.2") is True
    assert compare_versions(parse("10.0"), ">", "9.99.99") is True


def test_compare_versions_trailing_zeros_are_equal():
    assert compare_versions(parse("1.0"), "==", "1.0.0") is True
    assert compare_versions(parse("1.0"), "!=", "1.0.0") is False
    assert compare_versions(parse("2"), ">=", "2.0.0") is True
    assert compare_versions(parse("2"), "<=", "2.0.0") is True


def test_compare_versions_pre_dev_and_post_releases_are_ordered():
    assert compare_versions(parse("2.0.0rc1"), "<", "2.0.0") is True
    assert compare_versions(parse("2.0.0rc1"), ">=", "2.0.0") is False
    assert compare_versions(parse("2.0.0.dev0"), "<", "2.0.0rc1") is True
    assert compare_versions(parse("2.0.0a1"), "<", "2.0.0b1") is True
    assert compare_versions(parse("2.0.0.post1"), ">", "2.0.0") is True


def test_compare_versions_local_version_label():
    assert compare_versions(parse("2.1.0+cpu"), ">=", "2.1.0") is True
    assert compare_versions(parse("2.1.0+cpu"), "==", "2.1.0") is False
    assert compare_versions(parse("2.1.0+cpu"), "==", "2.1.0+cpu") is True
    assert compare_versions(parse("2.1.0+cpu"), "<", "2.1.1") is True


def test_compare_versions_requirement_with_pre_release():
    assert compare_versions(parse("0.18.2"), ">=", "0.18.2rc1") is True
    assert compare_versions(parse("0.18.2"), "==", "0.18.2rc1") is False


# ---------------------------------------------------------------------------
# compare_versions with a library name
# ---------------------------------------------------------------------------


def test_compare_versions_reads_the_installed_version_of_a_library():
    installed = pytest.__version__
    assert compare_versions("pytest", "==", installed) is True
    assert compare_versions("pytest", "!=", installed) is False
    assert compare_versions("pytest", ">=", installed) is True
    assert compare_versions("pytest", "<=", installed) is True
    assert compare_versions("pytest", ">", installed) is False
    assert compare_versions("pytest", "<", installed) is False


def test_compare_versions_library_against_far_bounds():
    assert compare_versions("pytest", ">", "0.0.1") is True
    assert compare_versions("pytest", "<", "0.0.1") is False
    assert compare_versions("pytest", "<", "99999.0") is True
    assert compare_versions("pytest", ">=", "99999.0") is False


def test_compare_versions_library_and_version_object_agree():
    installed = parse(pytest.__version__)
    for operation in OPERATIONS:
        for requirement in ("0.0.1", pytest.__version__, "99999.0"):
            assert compare_versions("pytest", operation, requirement) == compare_versions(
                installed, operation, requirement
            )


def test_compare_versions_unknown_library_raises_import_error():
    with pytest.raises(ImportError):
        compare_versions("nanolize-no-such-distribution-xyz", ">=", "1.0")


# ---------------------------------------------------------------------------
# rejected input
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("operation", ["~=", "=", "", "gt", "=>", " >", "==="])
def test_compare_versions_rejects_unknown_operation(operation):
    with pytest.raises(ValueError) as raised:
        compare_versions(parse("1.0"), operation, "1.0")
    message = str(raised.value)
    assert message.startswith("`operation` must be one of ")
    assert message.endswith(f", received {operation}")
    for known in OPERATIONS:
        assert repr(known) in message


def test_compare_versions_checks_the_operation_before_the_library():
    with pytest.raises(ValueError, match="`operation` must be one of"):
        compare_versions("nanolize-no-such-distribution-xyz", "~=", "1.0")


def test_compare_versions_rejects_a_requirement_that_is_no_version():
    with pytest.raises(ValueError):
        compare_versions(parse("1.0"), ">=", "not a version")


# ---------------------------------------------------------------------------
# is_torch_version
# ---------------------------------------------------------------------------


def test_is_torch_version_against_the_installed_torch():
    installed = str(torch.__version__)
    assert is_torch_version("==", installed) is True
    assert is_torch_version("!=", installed) is False
    assert is_torch_version(">=", installed) is True
    assert is_torch_version("<=", installed) is True
    assert is_torch_version(">", installed) is False
    assert is_torch_version("<", installed) is False


def test_is_torch_version_against_far_bounds():
    assert is_torch_version(">", "0.0.1") is True
    assert is_torch_version(">=", "0.0.1") is True
    assert is_torch_version("!=", "0.0.1") is True
    assert is_torch_version("==", "0.0.1") is False
    assert is_torch_version("<", "0.0.1") is False
    assert is_torch_version("<", "99999.0") is True
    assert is_torch_version("<=", "99999.0") is True
    assert is_torch_version(">", "99999.0") is False
    assert is_torch_version("==", "99999.0") is False


def test_is_torch_version_agrees_with_compare_versions():
    installed = parse(str(torch.__version__))
    for operation in OPERATIONS:
        for requirement in ("1.12", "2.6", "2.7.0", str(torch.__version__), "99999.0"):
            assert is_torch_version(operation, requirement) == compare_versions(installed, operation, requirement)
            assert is_torch_version(operation, requirement) == compare_versions("torch", operation, requirement)


def test_is_torch_version_rejects_unknown_operation():
    with pytest.raises(ValueError) as raised:
        is_torch_version("~=", "2.0")
    message = str(raised.value)
    assert message.startswith("`operation` must be one of ")
    assert message.endswith(", received ~=")


def test_is_torch_version_rejects_a_reference_that_is_no_version():
    with pytest.raises(ValueError):
        is_torch_version(">=", "two point zero")


# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------


def test_fsdp_constants_values():
    assert FSDP_SHARDING_STRATEGY == [
        "FULL_SHARD",
        "SHARD_GRAD_OP",
        "NO_SHARD",
        "HYBRID_SHARD",
        "HYBRID_SHARD_ZERO2",
    ]
    assert FSDP_AUTO_WRAP_POLICY == ["TRANSFORMER_BASED_WRAP", "SIZE_BASED_WRAP", "NO_WRAP"]
    assert FSDP_BACKWARD_PREFETCH == ["BACKWARD_PRE", "BACKWARD_POST", "NO_PREFETCH"]
    assert FSDP_STATE_DICT_TYPE == ["FULL_STATE_DICT", "LOCAL_STATE_DICT", "SHARDED_STATE_DICT"]
    assert FSDP2_STATE_DICT_TYPE == ["SHARDED_STATE_DICT", "FULL_STATE_DICT"]
    # The positions are what the command line's numbered choices index into.
    assert FSDP_SHARDING_STRATEGY.index("FULL_SHARD") == 0
    assert FSDP_SHARDING_STRATEGY.index("HYBRID_SHARD_ZERO2") == 4
    assert FSDP_STATE_DICT_TYPE.index("SHARDED_STATE_DICT") == 2
    assert FSDP2_STATE_DICT_TYPE.index("SHARDED_STATE_DICT") == 0
    # The versions below are usable as requirements of a comparison.
    assert compare_versions(parse("1.0"), "<", BETA_TP_AVAILABLE_TRANSFORMERS_VERSION) is True


def test_beta_version_constants_values_and_use_as_requirements():
    assert BETA_TP_AVAILABLE_TRANSFORMERS_VERSION == "4.52.0"
    assert BETA_SP_AVAILABLE_DEEPSPEED_VERSION == "0.18.2"
    assert compare_versions(parse("4.52.0"), ">=", BETA_TP_AVAILABLE_TRANSFORMERS_VERSION) is True
    assert compare_versions(parse("4.51.3"), ">=", BETA_TP_AVAILABLE_TRANSFORMERS_VERSION) is False
    assert compare_versions(parse("5.0.0"), ">=", BETA_TP_AVAILABLE_TRANSFORMERS_VERSION) is True
    assert compare_versions(parse("0.18.2"), ">=", BETA_SP_AVAILABLE_DEEPSPEED_VERSION) is True
    assert compare_versions(parse("0.18.1"), ">=", BETA_SP_AVAILABLE_DEEPSPEED_VERSION) is False
    assert compare_versions(parse("0.18.10"), ">=", BETA_SP_AVAILABLE_DEEPSPEED_VERSION) is True


def test_supported_layers_for_upcasting():
    assert SUPPORTED_PYTORCH_LAYERS_FOR_UPCASTING == (
        torch.nn.Conv1d,
        torch.nn.Conv2d,
        torch.nn.Conv3d,
        torch.nn.ConvTranspose1d,
        torch.nn.ConvTranspose2d,
        torch.nn.ConvTranspose3d,
        torch.nn.Linear,
    )
    # The constant is usable as the class argument of isinstance.
    assert isinstance(torch.nn.Linear(2, 3), SUPPORTED_PYTORCH_LAYERS_FOR_UPCASTING)
    assert isinstance(torch.nn.Conv2d(1, 1, 1), SUPPORTED_PYTORCH_LAYERS_FOR_UPCASTING)
    assert isinstance(torch.nn.ConvTranspose1d(1, 1, 1), SUPPORTED_PYTORCH_LAYERS_FOR_UPCASTING)
    assert not isinstance(torch.nn.LayerNorm(2), SUPPORTED_PYTORCH_LAYERS_FOR_UPCASTING)
    assert not isinstance(torch.nn.Embedding(2, 2), SUPPORTED_PYTORCH_LAYERS_FOR_UPCASTING)
    assert not isinstance(torch.nn.ReLU(), SUPPORTED_PYTORCH_LAYERS_FOR_UPCASTING)
    # Used here so that the file depends on the leaf's functions as well as on its constants.
    assert is_torch_version(">", "0.0.1") is True
