# Copyright 2025 The HuggingFace Team. All rights reserved.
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

"""Scenarios of the command lines of big_model_inference.py and fsdp2/main.py: one input each."""

import contextlib
import io
import pathlib
import runpy
import sys


ROOT = pathlib.Path(__file__).resolve().parents[3]
BIG_MODEL = ROOT / "benchmarks" / "big_model_inference" / "big_model_inference.py"
FSDP2_MAIN = ROOT / "benchmarks" / "fsdp2" / "main.py"


def run_program(program, *arguments):
    directory = str(program.parent)
    saved_argv = sys.argv
    known = set(sys.modules)
    sys.argv = [str(program), *arguments]
    sys.path.insert(0, directory)
    try:
        runpy.run_path(str(program), run_name="__main__")
    finally:
        sys.argv = saved_argv
        sys.path.remove(directory)
        for name in sorted(set(sys.modules) - known):
            location = getattr(sys.modules[name], "__file__", None)
            if location and pathlib.Path(location).parent == program.parent:
                sys.modules.pop(name)


def exit_of(program, *arguments):
    """The exit status and the last line of standard error (the usage above it follows the terminal's width)."""
    error = io.StringIO()
    with contextlib.redirect_stderr(error), contextlib.redirect_stdout(io.StringIO()):
        try:
            run_program(program, *arguments)
        except SystemExit as stop:
            lines = error.getvalue().splitlines()
            return [stop.code, lines[-1] if lines else ""]
    return "no exit"


def error_kind(program, *arguments):
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        try:
            run_program(program, *arguments)
        except (AttributeError, ValueError) as error:
            return type(error).__name__
    return "no error"


def scenario_big_model_unknown_model_without_is_causal():
    run_program(BIG_MODEL, "some/unknown-model")


def scenario_big_model_unknown_model_with_tokenizer_and_revision():
    run_program(BIG_MODEL, "some/unknown-model", "--tokenizer_name", "tok", "--model_revision", "rev")


def scenario_big_model_known_name_in_other_case():
    run_program(BIG_MODEL, "OPT")


def scenario_big_model_no_arguments():
    return exit_of(BIG_MODEL)


def scenario_big_model_two_model_names():
    return exit_of(BIG_MODEL, "opt", "T0pp")


def scenario_big_model_is_causal_without_value():
    return exit_of(BIG_MODEL, "some/unknown-model", "--is_causal")


def scenario_big_model_is_causal_empty_string_and_unknown_dtype():
    return error_kind(BIG_MODEL, "some/unknown-model", "--is_causal", "", "--torch_dtype", "no_such_dtype")


def scenario_big_model_is_causal_false_word_and_unknown_dtype():
    return error_kind(BIG_MODEL, "some/unknown-model", "--is_causal", "False", "--torch_dtype", "no_such_dtype")


def scenario_big_model_known_model_and_unknown_dtype():
    return error_kind(BIG_MODEL, "gpt-neox", "--torch_dtype", "no_such_dtype")


def scenario_big_model_abbreviated_option():
    return error_kind(BIG_MODEL, "some/unknown-model", "--is_c", "True", "--torch_d", "no_such_dtype")


def scenario_fsdp2_main_batch_size_not_an_int():
    return exit_of(FSDP2_MAIN, "--batch_size", "abc")


def scenario_fsdp2_main_block_size_float():
    return exit_of(FSDP2_MAIN, "--block_size", "12.5")


def scenario_fsdp2_main_dataset_fraction_not_a_number():
    return exit_of(FSDP2_MAIN, "--dataset_fraction", "all")


def scenario_fsdp2_main_output_dir_without_value():
    return exit_of(FSDP2_MAIN, "--output_dir")


def scenario_fsdp2_main_save_memory_snapshot_with_value():
    return exit_of(FSDP2_MAIN, "--save_memory_snapshot", "1")


def scenario_fsdp2_main_unknown_option():
    return exit_of(FSDP2_MAIN, "--learning_rate", "0.1")


def scenario_fsdp2_main_help_with_bad_value_before_it():
    return exit_of(FSDP2_MAIN, "--batch_size", "abc", "--help")
