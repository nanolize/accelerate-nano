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
"""Inputs of `accelerate estimate-memory` that need no network: names, command lines, refusals."""

import argparse
import contextlib
import io
import os
import runpy
import sys
from pathlib import Path

from accelerate.commands.estimate import (
    add_timm_hub_prefix,
    estimate_command,
    estimate_command_parser,
    gather_data,
)


PROGRAM = Path(__file__).resolve().parents[3] / "src" / "accelerate" / "commands" / "estimate.py"


def parsed(argv):
    """What the standalone parser makes of `argv`: the four values, or the exit status and the reason."""
    stderr = io.StringIO()
    try:
        with contextlib.redirect_stderr(stderr):
            args = estimate_command_parser().parse_args(argv)
    except SystemExit as exit_:
        return {"exit": exit_.code, "reason": stderr.getvalue().strip().rpartition("error: ")[2]}
    return {
        "model_name": args.model_name,
        "library_name": args.library_name,
        "dtypes": args.dtypes,
        "trust_remote_code": args.trust_remote_code,
        "has_func": hasattr(args, "func"),
    }


def run_program(arguments):
    """Runs the program with a fixed name and width; returns its exit status and prints what it printed."""
    saved_argv = sys.argv
    saved_columns = os.environ.get("COLUMNS")
    sys.argv = ["estimate.py"] + list(arguments)
    os.environ["COLUMNS"] = "100"
    try:
        runpy.run_path(str(PROGRAM), run_name="__main__")
    except SystemExit as exit_:
        return exit_.code
    finally:
        sys.argv = saved_argv
        if saved_columns is None:
            os.environ.pop("COLUMNS", None)
        else:
            os.environ["COLUMNS"] = saved_columns
    return None


def scenario_prefix_empty_name():
    return add_timm_hub_prefix("")


def scenario_prefix_bare_architecture_name():
    return add_timm_hub_prefix("convnext_tiny.fb_in22k")


def scenario_prefix_repo_id():
    return add_timm_hub_prefix("timm/convnext_tiny.fb_in22k")


def scenario_prefix_slash_only():
    return add_timm_hub_prefix("/")


def scenario_prefix_colon_only():
    return add_timm_hub_prefix(":")


def scenario_prefix_several_slashes():
    return add_timm_hub_prefix("org/team/model/v2")


def scenario_prefix_already_hf_hub():
    return add_timm_hub_prefix("hf-hub:timm/convnext_tiny.fb_in22k")


def scenario_prefix_local_dir_source():
    return add_timm_hub_prefix("local-dir:./checkpoints/model")


def scenario_prefix_colon_after_repo_id():
    return add_timm_hub_prefix("timm/convnext_tiny@main:latest")


def scenario_prefix_leading_and_trailing_spaces():
    return add_timm_hub_prefix("  timm/convnext_tiny  ")


def scenario_prefix_non_ascii_repo_id():
    return add_timm_hub_prefix("usuario/modelo-pequeño")


def scenario_prefix_applied_three_times():
    name = "timm/convnext_tiny"
    return [add_timm_hub_prefix(name), add_timm_hub_prefix(add_timm_hub_prefix(add_timm_hub_prefix(name)))]


def scenario_parse_model_name_only():
    return parsed(["openai-community/gpt2"])


def scenario_parse_every_option():
    return parsed(["m", "--library_name", "transformers", "--dtypes", "int4", "int8", "--trust_remote_code"])


def scenario_parse_dashed_option_spellings():
    return parsed(["m", "--library-name", "timm", "--trust-remote-code"])


def scenario_parse_library_name_given_twice():
    return parsed(["m", "--library_name", "timm", "--library_name", "transformers"])


def scenario_parse_dtypes_given_twice():
    return parsed(["m", "--dtypes", "int8", "float16", "--dtypes", "int4"])


def scenario_parse_same_dtype_repeated():
    return parsed(["m", "--dtypes", "float32", "float32", "float32"])


def scenario_parse_trust_remote_code_given_twice():
    return parsed(["--trust_remote_code", "m", "--trust_remote_code"])


def scenario_parse_double_dash_before_model_name():
    return parsed(["--dtypes", "int8", "--", "m"])


def scenario_parse_equals_sign_values():
    return parsed(["m", "--library_name=timm", "--dtypes=float16"])


def scenario_parse_model_name_that_looks_like_a_number():
    return parsed(["42"])


def scenario_parse_no_arguments():
    return parsed([])


def scenario_parse_two_model_names():
    return parsed(["first", "second"])


def scenario_parse_unknown_dtype():
    return parsed(["m", "--dtypes", "bfloat16"])


def scenario_parse_dtype_in_upper_case():
    return parsed(["m", "--dtypes", "INT8"])


def scenario_parse_dtypes_without_value():
    return parsed(["m", "--dtypes"])


def scenario_parse_dtypes_before_model_name():
    return parsed(["--dtypes", "float32", "m"])


def scenario_parse_unknown_library():
    return parsed(["m", "--library_name", "diffusers"])


def scenario_parse_library_name_without_value():
    return parsed(["m", "--library_name"])


def scenario_parse_trust_remote_code_with_value():
    return parsed(["m", "--trust_remote_code=yes"])


def scenario_parse_unknown_option():
    return parsed(["m", "--device", "cuda"])


def scenario_subcommand_defaults():
    root = argparse.ArgumentParser(prog="accelerate")
    estimate_command_parser(root.add_subparsers())
    args = root.parse_args(["estimate-memory", "m"])
    return {
        "model_name": args.model_name,
        "library_name": args.library_name,
        "dtypes": args.dtypes,
        "trust_remote_code": args.trust_remote_code,
        "func_is_estimate_command": args.func == estimate_command,
    }


def scenario_subcommand_parser_program_name():
    root = argparse.ArgumentParser(prog="accelerate")
    return estimate_command_parser(root.add_subparsers()).prog


def scenario_subcommand_without_model_name():
    root = argparse.ArgumentParser(prog="accelerate")
    estimate_command_parser(root.add_subparsers())
    stderr = io.StringIO()
    try:
        with contextlib.redirect_stderr(stderr):
            root.parse_args(["estimate-memory"])
    except SystemExit as exit_:
        return [exit_.code, stderr.getvalue().strip().rpartition("error: ")[2]]
    return None


def scenario_program_help():
    return run_program(["--help"])


def scenario_program_without_arguments():
    return run_program([])


def scenario_program_unknown_dtype():
    return run_program(["m", "--dtypes", "float8"])


def scenario_program_unknown_library():
    return run_program(["m", "--library_name", "sentence-transformers"])


def scenario_program_model_name_with_three_parts():
    return run_program(["org/team/model", "--dtypes", "float32"])


def scenario_gather_data_model_name_with_three_parts():
    args = argparse.Namespace(
        model_name="org/team/model", library_name=None, trust_remote_code=False, dtypes=["float32"]
    )
    return gather_data(args)


def scenario_gather_data_model_name_with_double_dash():
    args = argparse.Namespace(
        model_name="org/my--model", library_name="transformers", trust_remote_code=False, dtypes=["int8"]
    )
    return gather_data(args)


def scenario_estimate_command_model_name_with_spaces():
    args = argparse.Namespace(
        model_name="my model", library_name="timm", trust_remote_code=False, dtypes=["float32", "int4"]
    )
    return estimate_command(args)


def scenario_estimate_command_model_name_ending_in_git():
    args = argparse.Namespace(
        model_name="org/model.git", library_name=None, trust_remote_code=True, dtypes=["float16"]
    )
    return estimate_command(args)


def scenario_estimate_command_empty_model_name():
    args = argparse.Namespace(model_name="", library_name=None, trust_remote_code=False, dtypes=["float32"])
    return estimate_command(args)
