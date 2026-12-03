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

"""Inputs of ``accelerate env`` whose results are recorded on the original.

Nothing shown here depends on the machine: of the printed report only the part
that renders the configuration file is returned.
"""

import argparse
import contextlib
import io
import json
import os

from accelerate.commands.env import env_command, env_command_parser


FIXED_KEYS = (
    "`Accelerate` version",
    "Platform",
    "`accelerate` bash location",
    "Python version",
    "Numpy version",
    "PyTorch version",
    "PyTorch accelerator",
    "System RAM",
)


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8", newline="\n")
    return str(path)


def run_quiet(argv):
    """Run the command and return its report and the lines it printed for the configuration."""
    args = env_command_parser().parse_args(argv)
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        info = env_command(args)
    text = stream.getvalue()
    lines = text.split("\n")
    start = len(lines)
    for index, line in enumerate(lines):
        if line.startswith("- `Accelerate` ") and line.endswith(":"):
            start = index
    return info, text, lines[start:]


def config_items(info):
    return [[key, repr(value)] for key, value in info["`Accelerate` configs"].items()]


def scenario_parser_no_arguments():
    args = env_command_parser().parse_args([])
    return sorted(vars(args).items())


def scenario_parser_config_file_given():
    args = env_command_parser().parse_args(["--config_file", "dir/my config.yaml"])
    return sorted(vars(args).items())


def scenario_parser_config_file_equals_form_empty_value():
    args = env_command_parser().parse_args(["--config_file="])
    return sorted(vars(args).items())


def scenario_parser_prog_and_defaults():
    parser = env_command_parser()
    return [parser.prog, parser.get_default("config_file"), parser.get_default("func")]


def scenario_subparser_named_env_under_root():
    root = argparse.ArgumentParser(prog="accelerate")
    parser = env_command_parser(subparsers=root.add_subparsers())
    args = root.parse_args(["env", "--config_file", "c.yaml"])
    return [parser.prog, args.config_file, args.func.__name__, sorted(vars(args))]


def scenario_parser_unknown_option():
    stream = io.StringIO()
    try:
        with contextlib.redirect_stderr(stream):
            env_command_parser().parse_args(["--bogus"])
    except SystemExit as error:
        return [error.code, stream.getvalue().strip().split("\n")[-1]]
    return "no exit"


def scenario_parser_config_file_missing_value():
    stream = io.StringIO()
    try:
        with contextlib.redirect_stderr(stream):
            env_command_parser().parse_args(["--config_file"])
    except SystemExit as error:
        return [error.code, stream.getvalue().strip().split("\n")[-1]]
    return "no exit"


def scenario_minimal_yaml_config(tmp_path):
    path = write(tmp_path, "config.yaml", "distributed_type: 'NO'\n")
    info, text, lines = run_quiet(["--config_file", path])
    return {"first_lines": text.split("\n")[:3], "config_lines": lines, "config": config_items(info)}


def scenario_report_keys_in_order(tmp_path):
    path = write(tmp_path, "config.yaml", "distributed_type: 'NO'\n")
    info, text, lines = run_quiet(["--config_file", path])
    keys = list(info)
    printed = [line.split(":")[0] for line in text.split("\n") if line.startswith("- ")]
    return {"first": keys[:8], "last": keys[-1], "printed_first": printed[:8], "printed_last": printed[-1]}


def scenario_full_cluster_yaml_config(tmp_path):
    text = (
        "compute_environment: LOCAL_MACHINE\n"
        "deepspeed_config: {}\n"
        "distributed_type: MULTI_GPU\n"
        "downcast_bf16: 'no'\n"
        "dynamo_backend: 'NO'\n"
        "fsdp_config: {}\n"
        "gpu_ids: 0,1\n"
        "machine_rank: 0\n"
        "main_process_ip: null\n"
        "main_process_port: null\n"
        "main_training_function: main\n"
        "megatron_lm_config: {}\n"
        "mixed_precision: bf16\n"
        "num_machines: 1\n"
        "num_processes: 2\n"
        "rdzv_backend: static\n"
        "same_network: true\n"
        "use_cpu: false\n"
    )
    info, text, lines = run_quiet(["--config_file", write(tmp_path, "config.yaml", text)])
    return {"config_lines": lines, "config": config_items(info)}


def scenario_yaml_config_with_nested_fsdp_and_dynamo(tmp_path):
    text = (
        "distributed_type: FSDP\n"
        "mixed_precision: 'no'\n"
        "num_processes: 2\n"
        "dynamo_config:\n"
        "  dynamo_backend: INDUCTOR\n"
        "fsdp_config:\n"
        "  fsdp_sharding_strategy: FULL_SHARD\n"
        "  fsdp_offload_params: false\n"
    )
    info, text, lines = run_quiet(["--config_file", write(tmp_path, "config.yaml", text)])
    return {"config_lines": lines, "config": config_items(info)}


def scenario_legacy_fp16_key_in_yaml(tmp_path):
    path = write(tmp_path, "config.yaml", "distributed_type: 'NO'\nfp16: true\n")
    info, text, lines = run_quiet(["--config_file", path])
    return {"config_lines": lines, "config": config_items(info)}


def scenario_json_config(tmp_path):
    values = {"distributed_type": "MULTI_CPU", "mixed_precision": "no", "num_processes": 4, "use_cpu": True}
    content = json.dumps(values)
    info, text, lines = run_quiet(["--config_file", write(tmp_path, "config.json", content)])
    return {"config_lines": lines, "config": config_items(info)}


def scenario_config_file_not_existing():
    return run_quiet(["--config_file", "no_such_dir_for_env/missing_config.yaml"])


def scenario_config_file_empty_string():
    return run_quiet(["--config_file", ""])


def scenario_config_without_distributed_type(tmp_path):
    path = write(tmp_path, "config.yaml", "mixed_precision: fp16\n")
    try:
        run_quiet(["--config_file", path])
    except ValueError as error:
        return ["ValueError", str(error)]
    return "no error"


def scenario_config_with_unknown_key(tmp_path):
    path = write(tmp_path, "config.yaml", "distributed_type: 'NO'\nsurprise_key: 1\n")
    try:
        run_quiet(["--config_file", path])
    except ValueError as error:
        return ["ValueError", str(error).replace(path, "<config>")]
    return "no error"


def scenario_config_with_invalid_distributed_type(tmp_path):
    path = write(tmp_path, "config.yaml", "distributed_type: SOMETHING_ELSE\n")
    try:
        run_quiet(["--config_file", path])
    except ValueError as error:
        return ["ValueError", str(error)]
    return "no error"


def scenario_same_config_reported_twice(tmp_path):
    path = write(tmp_path, "config.yaml", "distributed_type: 'NO'\nmixed_precision: fp16\n")
    first_info, first_text, first_lines = run_quiet(["--config_file", path])
    second_info, second_text, second_lines = run_quiet(["--config_file", path])
    return {
        "equal_reports": first_info == second_info,
        "equal_text": first_text == second_text,
        "second_config_lines": second_lines,
    }


def scenario_report_after_missing_file_failure(tmp_path):
    try:
        run_quiet(["--config_file", str(tmp_path / "missing.yaml")])
        failure = "no error"
    except FileNotFoundError:
        failure = "FileNotFoundError"
    path = write(tmp_path, "config.yaml", "distributed_type: 'NO'\n")
    info, text, lines = run_quiet(["--config_file", path])
    return [failure, lines[:4], sorted(key for key in info if key in FIXED_KEYS) == sorted(FIXED_KEYS)]


def scenario_no_accelerate_executable_on_path(tmp_path):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    path = write(tmp_path, "config.yaml", "distributed_type: 'NO'\n")
    saved = os.environ.get("PATH")
    os.environ["PATH"] = str(empty_dir)
    try:
        info, text, lines = run_quiet(["--config_file", path])
    finally:
        if saved is None:
            os.environ.pop("PATH", None)
        else:
            os.environ["PATH"] = saved
    printed = [line for line in text.split("\n") if "bash location" in line]
    return [info["`accelerate` bash location"], printed]


def scenario_accelerate_executable_on_path(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    executable = bin_dir / "accelerate"
    executable.write_text("#!/bin/sh\n", encoding="utf-8", newline="\n")
    executable.chmod(0o755)
    path = write(tmp_path, "config.yaml", "distributed_type: 'NO'\n")
    saved = os.environ.get("PATH")
    os.environ["PATH"] = str(bin_dir)
    try:
        info, text, lines = run_quiet(["--config_file", path])
    finally:
        if saved is None:
            os.environ.pop("PATH", None)
        else:
            os.environ["PATH"] = saved
    location = info["`accelerate` bash location"]
    printed = [line.replace(str(bin_dir), "<bin>") for line in text.split("\n") if "bash location" in line]
    location = location.replace(str(bin_dir), "<bin>").replace(os.sep, "/")
    return [location, [line.replace(os.sep, "/") for line in printed]]
