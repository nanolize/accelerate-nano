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

"""Tests of ``accelerate env``: the parser, the report it returns and what it prints."""

import argparse
import json
import os
import platform
import re

import numpy as np
import psutil
import pytest
import torch

import accelerate
from accelerate.commands.env import env_command, env_command_parser


BASE_KEYS = [
    "`Accelerate` version",
    "Platform",
    "`accelerate` bash location",
    "Python version",
    "Numpy version",
    "PyTorch version",
    "PyTorch accelerator",
    "System RAM",
]
CONFIG_KEY = "`Accelerate` configs"
ACCELERATORS = {"N/A", "SUPA", "CUDA", "XPU", "MLU", "SDAA", "MUSA", "NPU", "NEURON", "MPS"}
DEVICE_KEYS = {
    "SUPA type",
    "GPU type",
    "XPU type",
    "MLU type",
    "SDAA type",
    "MUSA type",
    "NEURON type",
    "MPS type",
    "CANN version",
}
BANNER = "\nCopy-and-paste the text below in your GitHub issue\n\n"

MINIMAL_YAML = "distributed_type: 'NO'\nmixed_precision: 'no'\n"
MINIMAL_CONFIG = {
    "compute_environment": "LOCAL_MACHINE",
    "distributed_type": "NO",
    "mixed_precision": "no",
    "use_cpu": False,
    "debug": False,
    "num_processes": 1,
    "machine_rank": 0,
    "num_machines": 1,
    "rdzv_backend": "static",
    "same_network": False,
    "main_training_function": "main",
    "enable_cpu_affinity": False,
    "downcast_bf16": False,
    "tpu_use_cluster": False,
    "tpu_use_sudo": False,
}
MINIMAL_CONFIG_LINES = [
    "\t- compute_environment: LOCAL_MACHINE",
    "\t- distributed_type: NO",
    "\t- mixed_precision: no",
    "\t- use_cpu: False",
    "\t- debug: False",
    "\t- num_processes: 1",
    "\t- machine_rank: 0",
    "\t- num_machines: 1",
    "\t- rdzv_backend: static",
    "\t- same_network: False",
    "\t- main_training_function: main",
    "\t- enable_cpu_affinity: False",
    "\t- downcast_bf16: False",
    "\t- tpu_use_cluster: False",
    "\t- tpu_use_sudo: False",
]


def write_yaml(tmp_path, text=MINIMAL_YAML, name="config.yaml"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8", newline="\n")
    return str(path)


def run_env(argv):
    return env_command(env_command_parser().parse_args(argv))



def test_parser_without_subparsers_is_standalone_parser():
    parser = env_command_parser()
    assert isinstance(parser, argparse.ArgumentParser)
    assert parser.prog == "Accelerate env command"
    # Only the config file option, which defaults to None; no `func` default is set.
    assert parser.parse_args([]) == argparse.Namespace(config_file=None)


def test_parser_explicit_none_subparsers_same_as_default():
    parser = env_command_parser(subparsers=None)
    assert parser.prog == "Accelerate env command"
    assert parser.parse_args(["--config_file", "a.yaml"]) == argparse.Namespace(config_file="a.yaml")


def test_parser_config_file_forms():
    parser = env_command_parser()
    assert parser.parse_args(["--config_file", "some/dir/cfg.yaml"]).config_file == "some/dir/cfg.yaml"
    assert parser.parse_args(["--config_file=cfg.json"]).config_file == "cfg.json"
    # The empty string is kept as given, it is not turned into the default.
    assert parser.parse_args(["--config_file", ""]).config_file == ""
    # The last occurrence wins.
    assert parser.parse_args(["--config_file", "a", "--config_file", "b"]).config_file == "b"


def test_parser_rejects_unknown_option(capsys):
    parser = env_command_parser()
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["--no_such_option"])
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "unrecognized arguments: --no_such_option" in captured.err


def test_parser_rejects_config_file_without_value(capsys):
    parser = env_command_parser()
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["--config_file"])
    assert excinfo.value.code == 2
    assert "--config_file" in capsys.readouterr().err


def test_parser_rejects_positional_argument(capsys):
    parser = env_command_parser()
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["extra"])
    assert excinfo.value.code == 2
    assert "unrecognized arguments: extra" in capsys.readouterr().err


def test_parser_help_names_option_and_its_description(monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", "200")
    parser = env_command_parser()
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["--help"])
    assert excinfo.value.code == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out.startswith("usage: Accelerate env command")
    assert "--config_file" in captured.out
    assert "The config file to use for the default values in the launching script." in captured.out


def test_parser_registered_on_subparsers_as_env():
    root = argparse.ArgumentParser(prog="accelerate")
    subparsers = root.add_subparsers()
    parser = env_command_parser(subparsers=subparsers)
    assert isinstance(parser, argparse.ArgumentParser)
    assert parser.prog == "accelerate env"

    args = root.parse_args(["env"])
    assert args.config_file is None
    assert args.func == env_command

    args = root.parse_args(["env", "--config_file", "x.yaml"])
    assert args == argparse.Namespace(config_file="x.yaml", func=env_command)

    # The sub-parser itself also carries the defaults.
    assert parser.parse_args([]) == argparse.Namespace(config_file=None, func=env_command)


def test_subparser_func_runs_the_env_command(tmp_path, capsys):
    config = write_yaml(tmp_path)
    root = argparse.ArgumentParser(prog="accelerate")
    env_command_parser(subparsers=root.add_subparsers())
    args = root.parse_args(["env", "--config_file", config])
    info = args.func(args)
    assert info[CONFIG_KEY] == MINIMAL_CONFIG
    assert "- `Accelerate` config passed:\n" in capsys.readouterr().out



def test_report_values_with_config_file(tmp_path):
    info = run_env(["--config_file", write_yaml(tmp_path)])

    assert isinstance(info, dict)
    keys = list(info)
    assert keys[:8] == BASE_KEYS
    assert keys[-1] == CONFIG_KEY
    # Between the fixed entries stands at most one entry describing the device.
    assert len(keys) in (9, 10)
    assert set(keys[8:-1]) <= DEVICE_KEYS

    assert info["`Accelerate` version"] == accelerate.__version__
    assert info["Platform"] == platform.platform()
    assert info["Python version"] == platform.python_version()
    assert info["Numpy version"] == np.__version__
    assert info["PyTorch version"] == str(torch.__version__)
    assert isinstance(info["PyTorch version"], str)
    assert info["System RAM"] == f"{psutil.virtual_memory().total / 1024**3:.2f} GB"
    assert re.fullmatch(r"\d+\.\d\d GB", info["System RAM"])
    assert info["PyTorch accelerator"] in ACCELERATORS
    assert info[CONFIG_KEY] == MINIMAL_CONFIG


def test_report_accelerator_and_device_entry_agree(tmp_path):
    info = run_env(["--config_file", write_yaml(tmp_path)])
    accelerator = info["PyTorch accelerator"]
    device_keys = list(info)[8:-1]
    expected = {
        "N/A": [],
        "SUPA": ["SUPA type"],
        "CUDA": ["GPU type"],
        "XPU": ["XPU type"],
        "MLU": ["MLU type"],
        "SDAA": ["SDAA type"],
        "MUSA": ["MUSA type"],
        "NPU": ["CANN version"],
        "NEURON": ["NEURON type"],
        "MPS": ["MPS type"],
    }
    assert device_keys == expected[accelerator]


def test_bash_location_found_on_path(monkeypatch, tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    executable = bin_dir / "accelerate"
    executable.write_text("#!/bin/sh\n", encoding="utf-8", newline="\n")
    executable.chmod(0o755)
    config = write_yaml(tmp_path)
    monkeypatch.setenv("PATH", str(bin_dir))

    info = run_env(["--config_file", config])

    assert info["`accelerate` bash location"] == os.path.join(str(bin_dir), "accelerate")


def test_bash_location_not_found_then_found(monkeypatch, tmp_path, capsys):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    executable = bin_dir / "accelerate"
    executable.write_text("#!/bin/sh\n", encoding="utf-8", newline="\n")
    executable.chmod(0o755)
    config = write_yaml(tmp_path)

    monkeypatch.setenv("PATH", str(empty_dir))
    info = run_env(["--config_file", config])
    assert info["`accelerate` bash location"] == "Not found"
    assert "- `accelerate` bash location: Not found\n" in capsys.readouterr().out

    # The location is looked up on every call, not remembered.
    monkeypatch.setenv("PATH", str(bin_dir))
    info = run_env(["--config_file", config])
    found = os.path.join(str(bin_dir), "accelerate")
    assert info["`accelerate` bash location"] == found
    assert f"- `accelerate` bash location: {found}\n" in capsys.readouterr().out


def test_non_executable_file_is_not_a_bash_location(monkeypatch, tmp_path):
    if platform.system() == "Windows":
        pytest.skip("permission bits do not decide what is executable on Windows")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    plain = bin_dir / "accelerate"
    plain.write_text("not a program\n", encoding="utf-8", newline="\n")
    plain.chmod(0o644)
    config = write_yaml(tmp_path)
    monkeypatch.setenv("PATH", str(bin_dir))

    info = run_env(["--config_file", config])

    assert info["`accelerate` bash location"] == "Not found"



def test_printed_text_with_config_file(tmp_path, capsys):
    info = run_env(["--config_file", write_yaml(tmp_path)])
    out = capsys.readouterr()
    assert out.err == ""

    assert out.out.startswith(BANNER)
    lines = out.out.removeprefix(BANNER).split("\n")
    # The text ends with a newline.
    assert lines[-1] == ""
    lines = lines[:-1]

    report = [(key, value) for key, value in info.items() if key != CONFIG_KEY]
    count = len(report)
    assert lines[:count] == [f"- {key}: {value}" for key, value in report]
    assert lines[0] == f"- `Accelerate` version: {accelerate.__version__}"
    assert lines[1] == f"- Platform: {platform.platform()}"
    assert lines[3] == f"- Python version: {platform.python_version()}"
    assert lines[4] == f"- Numpy version: {np.__version__}"
    assert lines[5] == f"- PyTorch version: {torch.__version__}"
    assert lines[count] == "- `Accelerate` config passed:"
    below = count + 1
    assert lines[below:] == MINIMAL_CONFIG_LINES


def test_printed_header_without_config_file(capsys):
    info = run_env([])
    out = capsys.readouterr().out

    assert out.startswith(BANNER)
    lines = out.removeprefix(BANNER).split("\n")
    assert lines[-1] == ""
    lines = lines[:-1]
    report = [(key, value) for key, value in info.items() if key != CONFIG_KEY]
    count = len(report)
    assert lines[:count] == [f"- {key}: {value}" for key, value in report]
    assert lines[count] == "- `Accelerate` default config:"
    below = count + 1
    assert "- `Accelerate` config passed:" not in lines

    # Whether a default configuration exists is a matter of the machine; either
    # way the report holds it and the text shows it.
    config = info[CONFIG_KEY]
    if isinstance(config, dict):
        assert lines[below:] == [f"\t- {key}: {value}" for key, value in config.items()]
    else:
        assert config == "Not found"
        assert lines[below:] == ["\tNot found"]


def test_report_without_config_file_has_same_fixed_entries():
    info = run_env([])
    keys = list(info)
    assert keys[:8] == BASE_KEYS
    assert keys[-1] == CONFIG_KEY
    assert info["`Accelerate` version"] == accelerate.__version__
    assert info["Python version"] == platform.python_version()
    assert info[CONFIG_KEY] == "Not found" or isinstance(info[CONFIG_KEY], dict)



def test_yaml_config_values_are_reported(tmp_path, capsys):
    text = (
        "compute_environment: LOCAL_MACHINE\n"
        "distributed_type: MULTI_GPU\n"
        "mixed_precision: fp16\n"
        "num_processes: 2\n"
        "gpu_ids: all\n"
        "use_cpu: false\n"
        "debug: true\n"
    )
    info = run_env(["--config_file", write_yaml(tmp_path, text)])
    config = info[CONFIG_KEY]
    assert config["compute_environment"] == "LOCAL_MACHINE"
    assert config["distributed_type"] == "MULTI_GPU"
    assert config["mixed_precision"] == "fp16"
    assert config["num_processes"] == 2
    assert config["gpu_ids"] == "all"
    assert config["use_cpu"] is False
    assert config["debug"] is True
    # Entries without a value and empty sub-configurations are left out.
    assert "main_process_ip" not in config
    assert "fsdp_config" not in config
    assert "deepspeed_config" not in config

    out = capsys.readouterr().out
    tail = out.split("- `Accelerate` config passed:\n", 1)[1]
    assert tail == "".join(f"\t- {key}: {value}\n" for key, value in config.items())
    assert "\t- distributed_type: MULTI_GPU\n" in tail
    assert "\t- num_processes: 2\n" in tail
    assert "\t- debug: True\n" in tail


def test_json_config_file_is_read(tmp_path, capsys):
    path = tmp_path / "config.json"
    content = json.dumps({"distributed_type": "NO", "mixed_precision": "bf16", "use_cpu": True})
    path.write_text(content, encoding="utf-8", newline="\n")
    info = run_env(["--config_file", str(path)])
    config = info[CONFIG_KEY]
    expected = dict(MINIMAL_CONFIG, mixed_precision="bf16", use_cpu=True)
    assert config == expected
    assert list(config) == list(MINIMAL_CONFIG)
    out = capsys.readouterr().out
    assert "- `Accelerate` config passed:\n" in out
    assert "\t- mixed_precision: bf16\n" in out
    assert "\t- use_cpu: True\n" in out


def test_missing_config_file_is_refused_before_anything_is_printed(tmp_path, capsys):
    missing = str(tmp_path / "missing.yaml")
    with pytest.raises(FileNotFoundError) as excinfo:
        run_env(["--config_file", missing])
    assert f"The passed configuration file `{missing}` does not exist." in str(excinfo.value)
    out = capsys.readouterr()
    assert out.out == ""


def test_empty_config_file_argument_is_a_missing_file(capsys):
    with pytest.raises(FileNotFoundError) as excinfo:
        run_env(["--config_file", ""])
    assert "The passed configuration file `` does not exist." in str(excinfo.value)
    assert capsys.readouterr().out == ""


def test_config_without_distributed_type_is_refused(tmp_path, capsys):
    config = write_yaml(tmp_path, "mixed_precision: 'no'\n")
    with pytest.raises(ValueError) as excinfo:
        run_env(["--config_file", config])
    assert "distributed_type" in str(excinfo.value)
    assert capsys.readouterr().out == ""


def test_config_with_unknown_key_is_refused(tmp_path):
    config = write_yaml(tmp_path, MINIMAL_YAML + "not_a_real_key: 3\n")
    with pytest.raises(ValueError) as excinfo:
        run_env(["--config_file", config])
    assert "not_a_real_key" in str(excinfo.value)



def test_repeated_calls_give_equal_reports_and_text(tmp_path, capsys):
    config = write_yaml(tmp_path)
    args = env_command_parser().parse_args(["--config_file", config])

    first = env_command(args)
    first_out = capsys.readouterr().out
    second = env_command(args)
    second_out = capsys.readouterr().out

    assert first == second
    assert list(first) == list(second)
    assert first_out == second_out
    assert first_out.count("Copy-and-paste the text below in your GitHub issue") == 1
    # The arguments are left as they were given.
    assert args == argparse.Namespace(config_file=config)


def test_changing_the_returned_report_does_not_change_the_next(tmp_path):
    config = write_yaml(tmp_path)
    first = run_env(["--config_file", config])
    first[CONFIG_KEY]["num_processes"] = 99
    first["Platform"] = "changed"
    first.pop("System RAM")

    second = run_env(["--config_file", config])
    assert second[CONFIG_KEY] == MINIMAL_CONFIG
    assert second["Platform"] == platform.platform()
    assert list(second)[:8] == BASE_KEYS


def test_call_after_failure_reports_normally(tmp_path, capsys):
    with pytest.raises(FileNotFoundError):
        run_env(["--config_file", str(tmp_path / "missing.yaml")])
    assert capsys.readouterr().out == ""

    info = run_env(["--config_file", write_yaml(tmp_path)])
    assert info[CONFIG_KEY] == MINIMAL_CONFIG
    out = capsys.readouterr().out
    assert out.startswith(BANNER)
    assert out.endswith("\n".join(MINIMAL_CONFIG_LINES) + "\n")


def test_config_file_is_read_again_on_each_call(tmp_path):
    config = write_yaml(tmp_path)
    first = run_env(["--config_file", config])
    assert first[CONFIG_KEY]["mixed_precision"] == "no"

    write_yaml(tmp_path, "distributed_type: 'NO'\nmixed_precision: fp16\n")
    second = run_env(["--config_file", config])
    assert second[CONFIG_KEY]["mixed_precision"] == "fp16"
    assert first[CONFIG_KEY]["mixed_precision"] == "no"
