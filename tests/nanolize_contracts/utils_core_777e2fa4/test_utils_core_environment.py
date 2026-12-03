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

"""Environment helpers of ``accelerate.utils``: convert_dict_to_env_variables, patch_environment,
clear_environment, purge_accelerate_environment and get_physical_cpu_count."""

import logging
import os

import psutil
import pytest

from accelerate.utils import (
    clear_environment,
    convert_dict_to_env_variables,
    get_physical_cpu_count,
    patch_environment,
    purge_accelerate_environment,
)


VAR_A = "NANOLIZE_UC_AA"
VAR_B = "NANOLIZE_UC_BB"
VAR_C = "NANOLIZE_UC_CC"
ACC_NEW = "ACCELERATE_NANOLIZE_UC_NEW"
ACC_OLD = "ACCELERATE_NANOLIZE_UC_OLD"
OTHER = "NANOLIZE_UC_NOT_ACCELERATE"


@pytest.fixture
def clean_env(monkeypatch):
    """Start every test without the variables the tests use, and restore the environment after."""
    names = (VAR_A, VAR_B, VAR_C, ACC_NEW, ACC_OLD, OTHER)
    for name in names:
        monkeypatch.delenv(name, raising=False)
    yield monkeypatch
    for name in names:
        os.environ.pop(name, None)


# ---------------------------------------------------------------------------
# convert_dict_to_env_variables
# ---------------------------------------------------------------------------


def test_convert_dict_keeps_valid_items_in_order_and_drops_bad_one():
    env = {"ACCELERATE_DEBUG_MODE": "1", "BAD_ENV_NAME": "<mything", "OTHER_ENV": "2"}
    assert convert_dict_to_env_variables(env) == ["ACCELERATE_DEBUG_MODE=1\n", "OTHER_ENV=2\n"]


def test_convert_dict_empty_input_gives_empty_list():
    assert convert_dict_to_env_variables({}) == []


def test_convert_dict_single_character_key_and_value_are_accepted():
    assert convert_dict_to_env_variables({"A": "b"}) == ["A=b\n"]


def test_convert_dict_keeps_other_punctuation():
    env = {"PATH_LIKE": "/usr/bin:/bin", "EQ": "a=b", "lower_case": "x,y|z"}
    assert convert_dict_to_env_variables(env) == [
        "PATH_LIKE=/usr/bin:/bin\n",
        "EQ=a=b\n",
        "lower_case=x,y|z\n",
    ]


@pytest.mark.parametrize("char", [";", "\n", "<", ">", " "])
def test_convert_dict_forbidden_character_in_value_is_skipped(char):
    env = {"GOOD": "1", "BAD": f"a{char}b", "ALSO_GOOD": "2"}
    assert convert_dict_to_env_variables(env) == ["GOOD=1\n", "ALSO_GOOD=2\n"]


@pytest.mark.parametrize("char", [";", "\n", "<", ">", " "])
def test_convert_dict_forbidden_character_in_key_is_skipped(char):
    env = {f"BA{char}D": "value", "GOOD": "1"}
    assert convert_dict_to_env_variables(env) == ["GOOD=1\n"]


def test_convert_dict_empty_key_or_empty_value_is_skipped():
    assert convert_dict_to_env_variables({"": "value"}) == []
    assert convert_dict_to_env_variables({"KEY": ""}) == []
    assert convert_dict_to_env_variables({"": "", "KEY": "v"}) == ["KEY=v\n"]


def test_convert_dict_all_items_invalid_gives_empty_list():
    assert convert_dict_to_env_variables({"A": "x y", "B": "<", "C": ""}) == []


def test_convert_dict_does_not_change_its_argument():
    env = {"GOOD": "1", "BAD": "a;b"}
    convert_dict_to_env_variables(env)
    assert env == {"GOOD": "1", "BAD": "a;b"}


def test_convert_dict_logs_a_warning_for_each_skipped_item(caplog):
    env = {"GOOD": "1", "BAD_ENV_NAME": "<mything", "EMPTY": ""}
    with caplog.at_level(logging.WARNING):
        result = convert_dict_to_env_variables(env)
    assert result == ["GOOD=1\n"]
    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert warnings == [
        "WARNING: Skipping BAD_ENV_NAME=<mything as it contains forbidden characters or missing values.",
        "WARNING: Skipping EMPTY= as it contains forbidden characters or missing values.",
    ]


def test_convert_dict_logs_nothing_when_everything_is_valid(caplog):
    with caplog.at_level(logging.WARNING):
        result = convert_dict_to_env_variables({"GOOD": "1"})
    assert result == ["GOOD=1\n"]
    assert [record for record in caplog.records if record.levelno >= logging.WARNING] == []


# ---------------------------------------------------------------------------
# patch_environment
# ---------------------------------------------------------------------------


def test_patch_environment_uppercases_keys_and_stringifies_values(clean_env):
    with patch_environment(nanolize_uc_aa=1, NANOLIZE_UC_BB=2.5, Nanolize_Uc_Cc=True):
        assert os.environ[VAR_A] == "1"
        assert os.environ[VAR_B] == "2.5"
        assert os.environ[VAR_C] == "True"
        assert "nanolize_uc_aa" not in os.environ
    assert VAR_A not in os.environ
    assert VAR_B not in os.environ
    assert VAR_C not in os.environ


def test_patch_environment_none_value_becomes_the_string_none(clean_env):
    with patch_environment(nanolize_uc_aa=None):
        assert os.environ[VAR_A] == "None"
    assert VAR_A not in os.environ


def test_patch_environment_without_arguments_changes_nothing(clean_env):
    before = dict(os.environ)
    with patch_environment():
        assert dict(os.environ) == before
    assert dict(os.environ) == before


def test_patch_environment_restores_a_preexisting_value(clean_env):
    clean_env.setenv(VAR_A, "original")
    with patch_environment(nanolize_uc_aa="patched", nanolize_uc_bb="new"):
        assert os.environ[VAR_A] == "patched"
        assert os.environ[VAR_B] == "new"
    assert os.environ[VAR_A] == "original"
    assert VAR_B not in os.environ


def test_patch_environment_nested_blocks_unwind_in_order(clean_env):
    with patch_environment(nanolize_uc_aa=1, NANOLIZE_UC_BB=2):
        assert os.environ.get(VAR_A) == "1"
        assert os.environ.get(VAR_B) == "2"

        with patch_environment(Nanolize_uc_aa=10, nanolize_uc_bb="20", nanolize_uc_cC=30):
            assert os.environ.get(VAR_A) == "10"
            assert os.environ.get(VAR_B) == "20"
            assert os.environ.get(VAR_C) == "30"

        assert os.environ.get(VAR_A) == "1"
        assert os.environ.get(VAR_B) == "2"
        assert VAR_C not in os.environ

    assert VAR_A not in os.environ
    assert VAR_B not in os.environ
    assert VAR_C not in os.environ


def test_patch_environment_cleans_up_when_the_block_raises(clean_env):
    clean_env.setenv(VAR_B, "kept")
    with pytest.raises(KeyError):
        with patch_environment(nanolize_uc_aa="x", nanolize_uc_bb="y"):
            assert os.environ[VAR_A] == "x"
            raise KeyError("boom")
    assert VAR_A not in os.environ
    assert os.environ[VAR_B] == "kept"


def test_patch_environment_undoes_changes_made_inside_the_block(clean_env):
    clean_env.setenv(VAR_B, "kept")
    with patch_environment(nanolize_uc_aa="x", nanolize_uc_bb="y"):
        os.environ.update({VAR_A: "changed inside", VAR_B: "changed inside"})
    assert VAR_A not in os.environ
    assert os.environ[VAR_B] == "kept"


def test_patch_environment_tolerates_a_variable_removed_inside_the_block(clean_env):
    clean_env.setenv(VAR_B, "kept")
    with patch_environment(nanolize_uc_aa="x", nanolize_uc_bb="y"):
        os.environ.pop(VAR_A)
        os.environ.pop(VAR_B)
    assert VAR_A not in os.environ
    assert os.environ[VAR_B] == "kept"


def test_patch_environment_leaves_other_variables_set_inside_the_block(clean_env):
    with patch_environment(nanolize_uc_aa="x"):
        os.environ.update({VAR_C: "set inside"})
    assert VAR_A not in os.environ
    assert os.environ[VAR_C] == "set inside"


def test_patch_environment_can_be_entered_again_after_exit(clean_env):
    for value in ("first", "second"):
        with patch_environment(nanolize_uc_aa=value):
            assert os.environ[VAR_A] == value
        assert VAR_A not in os.environ


# ---------------------------------------------------------------------------
# clear_environment
# ---------------------------------------------------------------------------


def test_clear_environment_empties_and_restores(clean_env):
    clean_env.setenv(VAR_A, "bar")
    before = dict(os.environ)
    assert before[VAR_A] == "bar"
    with clear_environment():
        inside = dict(os.environ)
        present = VAR_A in os.environ
    assert inside == {}
    assert present is False
    assert dict(os.environ) == before


def test_clear_environment_drops_what_the_block_sets(clean_env):
    clean_env.setenv(VAR_A, "bar")
    before = dict(os.environ)
    with clear_environment():
        os.environ.update({VAR_A: "new_bar", VAR_B: "added"})
        inside = dict(os.environ)
    assert inside == {VAR_A: "new_bar", VAR_B: "added"}
    assert os.environ[VAR_A] == "bar"
    assert VAR_B not in os.environ
    assert dict(os.environ) == before


def test_clear_environment_restores_when_the_block_raises(clean_env):
    clean_env.setenv(VAR_A, "bar")
    before = dict(os.environ)
    with pytest.raises(RuntimeError, match="boom"):
        with clear_environment():
            os.environ.update({VAR_B: "added"})
            raise RuntimeError("boom")
    assert dict(os.environ) == before


def test_clear_environment_nested_and_repeated(clean_env):
    clean_env.setenv(VAR_A, "bar")
    before = dict(os.environ)
    with clear_environment():
        os.environ.update({VAR_B: "outer"})
        with clear_environment():
            innermost = dict(os.environ)
        after_inner = dict(os.environ)
    assert innermost == {}
    assert after_inner == {VAR_B: "outer"}
    assert dict(os.environ) == before
    with clear_environment():
        second = dict(os.environ)
    assert second == {}
    assert dict(os.environ) == before


def test_patch_environment_inside_clear_environment(clean_env):
    before = dict(os.environ)
    with clear_environment():
        with patch_environment(nanolize_uc_aa=3):
            inside = dict(os.environ)
        after_patch = dict(os.environ)
    assert inside == {VAR_A: "3"}
    assert after_patch == {}
    assert dict(os.environ) == before


# ---------------------------------------------------------------------------
# purge_accelerate_environment
# ---------------------------------------------------------------------------


def test_purge_function_removes_new_accelerate_variables_and_returns_result(clean_env):
    seen = {}

    @purge_accelerate_environment
    def add(a, b=0, *, c=0):
        os.environ.update({ACC_NEW: "fp16", OTHER: "stays"})
        seen["inside"] = os.environ.get(ACC_NEW)
        return a + b + c

    assert add(1, 2, c=3) == 6
    assert seen == {"inside": "fp16"}
    assert ACC_NEW not in os.environ
    assert os.environ[OTHER] == "stays"


def test_purge_function_restores_a_preexisting_accelerate_variable(clean_env):
    clean_env.setenv(ACC_OLD, "before")

    @purge_accelerate_environment
    def change():
        os.environ.update({ACC_OLD: "changed", ACC_NEW: "1"})
        return os.environ[ACC_OLD]

    assert change() == "changed"
    assert os.environ[ACC_OLD] == "before"
    assert ACC_NEW not in os.environ


def test_purge_function_cleans_up_when_the_function_raises(clean_env):
    clean_env.setenv(ACC_OLD, "before")

    @purge_accelerate_environment
    def fail():
        os.environ.update({ACC_OLD: "changed", ACC_NEW: "1"})
        raise LookupError("boom")

    with pytest.raises(LookupError, match="boom"):
        fail()
    assert os.environ[ACC_OLD] == "before"
    assert ACC_NEW not in os.environ


def test_purge_function_keeps_the_name_and_works_on_every_call(clean_env):
    def set_var(value):
        os.environ.update({ACC_NEW: value})
        return value

    wrapped = purge_accelerate_environment(set_var)
    assert wrapped.__name__ == "set_var"
    assert callable(wrapped)
    for value in ("one", "two"):
        assert wrapped(value) == value
        assert ACC_NEW not in os.environ


def test_purge_does_nothing_before_the_function_is_called(clean_env):
    clean_env.setenv(ACC_OLD, "before")
    calls = []

    @purge_accelerate_environment
    def record():
        calls.append(os.environ.get(ACC_OLD))

    assert calls == []
    assert os.environ[ACC_OLD] == "before"
    record()
    assert calls == ["before"]
    assert os.environ[ACC_OLD] == "before"


def test_purge_class_wraps_test_methods_only(clean_env):
    @purge_accelerate_environment
    class Suite:
        def test_sets(self, value):
            os.environ.update({ACC_NEW: value})
            return os.environ[ACC_NEW]

        def helper_sets(self, value):
            os.environ.update({ACC_NEW: value})
            return os.environ[ACC_NEW]

    assert isinstance(Suite, type)
    assert Suite.__name__ == "Suite"
    suite = Suite()
    assert suite.test_sets("a") == "a"
    assert ACC_NEW not in os.environ
    # A method whose name does not start with "test" is left as it is.
    assert suite.helper_sets("b") == "b"
    assert os.environ[ACC_NEW] == "b"


def test_purge_class_covers_methods_of_subclasses(clean_env):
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
    assert child.test_child() == "child"
    assert ACC_NEW not in os.environ
    assert child.test_base() == "base"
    assert ACC_NEW not in os.environ
    assert child.other() == "other"
    assert os.environ[ACC_NEW] == "other"


def test_purge_class_methods_restore_preexisting_values(clean_env):
    clean_env.setenv(ACC_OLD, "before")

    @purge_accelerate_environment
    class Suite:
        def test_first(self):
            os.environ.update({ACC_OLD: "changed", ACC_NEW: "1"})

        def test_second(self):
            return (os.environ.get(ACC_OLD), os.environ.get(ACC_NEW))

    suite = Suite()
    assert suite.test_first() is None
    assert suite.test_second() == ("before", None)
    assert os.environ[ACC_OLD] == "before"
    assert ACC_NEW not in os.environ


# ---------------------------------------------------------------------------
# get_physical_cpu_count
# ---------------------------------------------------------------------------


def test_get_physical_cpu_count_is_a_positive_int_matching_psutil():
    count = get_physical_cpu_count()
    assert isinstance(count, int)
    assert count >= 1
    physical = psutil.cpu_count(logical=False)
    logical = psutil.cpu_count(logical=True)
    if physical:
        assert count == physical
    elif logical:
        assert count == logical
    else:
        assert count == 1
    assert get_physical_cpu_count() == count
