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

"""Inputs for the environment helpers, the version comparison and the probes whose answer does not
depend on the machine. Each function gives one input; nothing is asserted here."""

import os

import torch
from packaging.version import parse

from accelerate.utils import (
    clear_environment,
    convert_dict_to_env_variables,
    is_bnb_available,
    is_mps_available,
    is_pytest_available,
    is_torch_version,
    is_torch_xla_available,
    patch_environment,
    purge_accelerate_environment,
)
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


VAR_A = "NANOLIZE_SC_AA"
VAR_B = "NANOLIZE_SC_BB"
VAR_C = "NANOLIZE_SC_CC"
ACC_NEW = "ACCELERATE_NANOLIZE_SC_NEW"
ACC_OLD = "ACCELERATE_NANOLIZE_SC_OLD"
OTHER = "NANOLIZE_SC_NOT_ACCELERATE"
NAMES = (VAR_A, VAR_B, VAR_C, ACC_NEW, ACC_OLD, OTHER)
OPERATIONS = (">", ">=", "==", "!=", "<=", "<")


def snapshot():
    """The scenario's own variables as they are now."""
    return {name: os.environ.get(name) for name in NAMES}


def forget():
    for name in NAMES:
        os.environ.pop(name, None)


# ---------------------------------------------------------------------------
# convert_dict_to_env_variables
# ---------------------------------------------------------------------------


def scenario_convert_dict_one_bad_value_between_two_good_items():
    return convert_dict_to_env_variables({"ACCELERATE_DEBUG_MODE": "1", "BAD_ENV_NAME": "<mything", "OTHER_ENV": "2"})


def scenario_convert_dict_empty_dict():
    return convert_dict_to_env_variables({})


def scenario_convert_dict_each_forbidden_character_in_a_value():
    env = {"SEMI": "a;b", "NEWLINE": "a\nb", "LESS": "a<b", "MORE": "a>b", "SPACE": "a b", "FINE": "a_b"}
    return convert_dict_to_env_variables(env)


def scenario_convert_dict_each_forbidden_character_in_a_key():
    env = {"SE;MI": "1", "NEW\nLINE": "2", "LE<SS": "3", "MO>RE": "4", "SP ACE": "5", "FINE": "6"}
    return convert_dict_to_env_variables(env)


def scenario_convert_dict_empty_key_and_empty_value():
    return convert_dict_to_env_variables({"": "value", "KEY": "", "KEPT": "v"})


def scenario_convert_dict_values_with_equals_colon_and_tab():
    return convert_dict_to_env_variables({"EQ": "a=b", "PATHS": "/usr/bin:/bin", "TAB": "a\tb", "QUOTE": "'x'"})


def scenario_convert_dict_called_twice_with_the_same_dict():
    env = {"GOOD": "1", "BAD": "x y"}
    return [convert_dict_to_env_variables(env), convert_dict_to_env_variables(env), env]


# ---------------------------------------------------------------------------
# patch_environment
# ---------------------------------------------------------------------------


def scenario_patch_environment_mixed_case_keys_and_non_string_values():
    forget()
    try:
        with patch_environment(nanolize_sc_aa=1, NANOLIZE_SC_BB=2.5, Nanolize_Sc_Cc=False):
            inside = snapshot()
        return [inside, snapshot()]
    finally:
        forget()


def scenario_patch_environment_list_and_none_values():
    forget()
    try:
        with patch_environment(nanolize_sc_aa=[1, 2], nanolize_sc_bb=None, nanolize_sc_cc=""):
            inside = snapshot()
        return [inside, snapshot()]
    finally:
        forget()


def scenario_patch_environment_over_an_existing_variable():
    forget()
    try:
        os.environ.update({VAR_A: "original"})
        with patch_environment(nanolize_sc_aa="patched", nanolize_sc_bb="new"):
            inside = snapshot()
        return [inside, snapshot()]
    finally:
        forget()


def scenario_patch_environment_nested_three_levels():
    forget()
    try:
        steps = []
        with patch_environment(nanolize_sc_aa=1):
            steps.append(snapshot())
            with patch_environment(nanolize_sc_aa=2, nanolize_sc_bb=2):
                steps.append(snapshot())
                with patch_environment(nanolize_sc_aa=3, nanolize_sc_bb=3, nanolize_sc_cc=3):
                    steps.append(snapshot())
                steps.append(snapshot())
            steps.append(snapshot())
        steps.append(snapshot())
        return steps
    finally:
        forget()


def scenario_patch_environment_block_changes_and_removes_variables():
    forget()
    try:
        os.environ.update({VAR_B: "kept"})
        with patch_environment(nanolize_sc_aa="x", nanolize_sc_bb="y", nanolize_sc_cc="z"):
            os.environ.update({VAR_A: "changed", VAR_B: "changed"})
            os.environ.pop(VAR_C)
            inside = snapshot()
        return [inside, snapshot()]
    finally:
        forget()


def scenario_patch_environment_block_raises():
    forget()
    try:
        os.environ.update({VAR_B: "kept"})
        caught = None
        try:
            with patch_environment(nanolize_sc_aa="x", nanolize_sc_bb="y"):
                raise KeyError("boom")
        except KeyError as error:
            caught = repr(error)
        return [caught, snapshot()]
    finally:
        forget()


def scenario_patch_environment_no_arguments():
    forget()
    try:
        before = dict(os.environ)
        with patch_environment():
            same_inside = dict(os.environ) == before
        return [same_inside, dict(os.environ) == before]
    finally:
        forget()


# ---------------------------------------------------------------------------
# clear_environment
# ---------------------------------------------------------------------------


def scenario_clear_environment_block_sets_variables():
    forget()
    try:
        os.environ.update({VAR_A: "bar"})
        before = dict(os.environ)
        with clear_environment():
            at_entry = dict(os.environ)
            os.environ.update({VAR_A: "new_bar", VAR_B: "added"})
            at_exit = dict(os.environ)
        return [at_entry, at_exit, snapshot(), dict(os.environ) == before]
    finally:
        forget()


def scenario_clear_environment_block_raises():
    forget()
    try:
        os.environ.update({VAR_A: "bar"})
        before = dict(os.environ)
        caught = None
        try:
            with clear_environment():
                os.environ.update({VAR_B: "added"})
                raise RuntimeError("boom")
        except RuntimeError as error:
            caught = repr(error)
        return [caught, snapshot(), dict(os.environ) == before]
    finally:
        forget()


def scenario_clear_environment_nested_then_entered_again():
    forget()
    try:
        os.environ.update({VAR_A: "bar"})
        before = dict(os.environ)
        steps = []
        with clear_environment():
            os.environ.update({VAR_B: "outer"})
            with clear_environment():
                steps.append(dict(os.environ))
                os.environ.update({VAR_C: "inner"})
            steps.append(dict(os.environ))
        steps.append(dict(os.environ) == before)
        with clear_environment():
            steps.append(dict(os.environ))
        steps.append(dict(os.environ) == before)
        return steps
    finally:
        forget()


def scenario_clear_environment_with_patch_environment_inside():
    forget()
    try:
        before = dict(os.environ)
        with clear_environment():
            with patch_environment(nanolize_sc_aa=3, nanolize_sc_bb="b"):
                inside = dict(os.environ)
            after_patch = dict(os.environ)
        return [inside, after_patch, dict(os.environ) == before]
    finally:
        forget()


# ---------------------------------------------------------------------------
# purge_accelerate_environment
# ---------------------------------------------------------------------------


def scenario_purge_function_sets_new_changes_old_and_sets_unrelated():
    forget()
    try:
        os.environ.update({ACC_OLD: "before"})

        @purge_accelerate_environment
        def work(a, b=2, *, c=3):
            os.environ.update({ACC_NEW: "fp16", ACC_OLD: "changed", OTHER: "stays"})
            return [a, b, c, snapshot()]

        return [work(1, c=5), snapshot(), work.__name__]
    finally:
        forget()


def scenario_purge_function_raises_after_setting_variables():
    forget()
    try:
        os.environ.update({ACC_OLD: "before"})

        @purge_accelerate_environment
        def fail():
            os.environ.update({ACC_NEW: "1", ACC_OLD: "changed"})
            raise LookupError("boom")

        caught = None
        try:
            fail()
        except LookupError as error:
            caught = repr(error)
        return [caught, snapshot()]
    finally:
        forget()


def scenario_purge_function_called_twice():
    forget()
    try:
        @purge_accelerate_environment
        def set_var(value):
            seen = os.environ.get(ACC_NEW)
            os.environ.update({ACC_NEW: value})
            return [seen, os.environ.get(ACC_NEW)]

        return [set_var("one"), snapshot(), set_var("two"), snapshot()]
    finally:
        forget()


def scenario_purge_class_test_method_and_helper_method():
    forget()
    try:
        @purge_accelerate_environment
        class Suite:
            def test_sets(self):
                os.environ.update({ACC_NEW: "from test"})
                return os.environ.get(ACC_NEW)

            def helper_sets(self):
                os.environ.update({ACC_NEW: "from helper"})
                return os.environ.get(ACC_NEW)

        suite = Suite()
        steps = [Suite.__name__, suite.test_sets(), snapshot(), suite.helper_sets(), snapshot()]
        return steps
    finally:
        forget()


def scenario_purge_class_subclass_defined_after_decoration():
    forget()
    try:
        @purge_accelerate_environment
        class Base:
            def test_base(self):
                os.environ.update({ACC_NEW: "base"})
                return "base"

        class Child(Base):
            def test_child(self):
                os.environ.update({ACC_NEW: "child"})
                return "child"

            def other(self):
                os.environ.update({ACC_NEW: "other"})
                return "other"

        child = Child()
        return [child.test_child(), snapshot(), child.test_base(), snapshot(), child.other(), snapshot()]
    finally:
        forget()


# ---------------------------------------------------------------------------
# compare_versions and is_torch_version
# ---------------------------------------------------------------------------


def scenario_compare_versions_every_operation_around_1_2_3():
    version = parse("1.2.3")
    return {
        operation: [compare_versions(version, operation, other) for other in ("1.2.2", "1.2.3", "1.2.4")]
        for operation in OPERATIONS
    }


def scenario_compare_versions_pre_post_dev_and_local_versions():
    pairs = [
        ("1.10.0", "1.9.0"),
        ("1.0", "1.0.0"),
        ("2.0.0rc1", "2.0.0"),
        ("2.0.0.dev0", "2.0.0a1"),
        ("2.0.0.post1", "2.0.0"),
        ("2.1.0+cpu", "2.1.0"),
        ("2.1.0+cpu", "2.1.0+cu121"),
        ("1!1.0", "2.0"),
        ("v1.2", "1.2"),
    ]
    return [
        [left, right, [compare_versions(parse(left), operation, right) for operation in OPERATIONS]]
        for left, right in pairs
    ]


def scenario_compare_versions_operation_tilde_equals():
    return compare_versions(parse("1.0"), "~=", "1.0")


def scenario_compare_versions_operation_empty_string():
    return compare_versions(parse("1.0"), "", "1.0")


def scenario_compare_versions_operation_none():
    return compare_versions(parse("1.0"), None, "1.0")


def scenario_compare_versions_unknown_operation_and_unknown_library():
    return compare_versions("nanolize-no-such-distribution-xyz", "=>", "1.0")


def scenario_compare_versions_installed_pytest_against_far_bounds():
    return [
        [compare_versions("pytest", operation, bound) for operation in OPERATIONS] for bound in ("0.0.1", "99999.0")
    ]


def scenario_is_torch_version_far_bounds():
    return [[is_torch_version(operation, bound) for operation in OPERATIONS] for bound in ("0.0.1", "99999.0")]


def scenario_is_torch_version_against_installed_version():
    return [is_torch_version(operation, str(torch.__version__)) for operation in OPERATIONS]


def scenario_is_torch_version_operation_equals_sign():
    return is_torch_version("=", "2.0")


def scenario_constants_as_requirements_and_choices():
    return {
        "tp": BETA_TP_AVAILABLE_TRANSFORMERS_VERSION,
        "sp": BETA_SP_AVAILABLE_DEEPSPEED_VERSION,
        "tp_met_by_4_52_0": compare_versions(parse("4.52.0"), ">=", BETA_TP_AVAILABLE_TRANSFORMERS_VERSION),
        "tp_met_by_4_51_9": compare_versions(parse("4.51.9"), ">=", BETA_TP_AVAILABLE_TRANSFORMERS_VERSION),
        "sp_met_by_0_18_2": compare_versions(parse("0.18.2"), ">=", BETA_SP_AVAILABLE_DEEPSPEED_VERSION),
        "sp_met_by_0_18_1": compare_versions(parse("0.18.1"), ">=", BETA_SP_AVAILABLE_DEEPSPEED_VERSION),
        "sharding": list(FSDP_SHARDING_STRATEGY),
        "auto_wrap": list(FSDP_AUTO_WRAP_POLICY),
        "prefetch": list(FSDP_BACKWARD_PREFETCH),
        "state_dict": list(FSDP_STATE_DICT_TYPE),
        "state_dict_fsdp2": list(FSDP2_STATE_DICT_TYPE),
        "upcasting": [layer.__name__ for layer in SUPPORTED_PYTORCH_LAYERS_FOR_UPCASTING],
    }


# ---------------------------------------------------------------------------
# probes whose answer does not depend on the machine
# ---------------------------------------------------------------------------


def scenario_is_torch_xla_available_both_checks_true():
    return is_torch_xla_available(check_is_tpu=True, check_is_gpu=True)


def scenario_is_mps_available_min_version_far_above_torch():
    return is_mps_available(min_version="99999.0")


def scenario_is_bnb_available_min_version_far_above_any_release():
    return bool(is_bnb_available(min_version="99999.0"))


def scenario_is_pytest_available_twice():
    return [bool(is_pytest_available()), bool(is_pytest_available())]
