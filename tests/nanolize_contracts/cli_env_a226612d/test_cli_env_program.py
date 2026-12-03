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

"""The program src/accelerate/commands/env.py, run as a user runs it."""

import os
import platform
import runpy
import sys
import warnings

import pytest

import accelerate


BANNER = "\nCopy-and-paste the text below in your GitHub issue\n\n"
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


def run_program(arguments):
    """Run the program with the given command line and return what it exits with."""
    saved = sys.argv
    sys.argv = ["env.py"] + list(arguments)
    try:
        with warnings.catch_warnings():
            # The module may already be imported by another test of the session.
            warnings.simplefilter("ignore", RuntimeWarning)
            with pytest.raises(SystemExit) as excinfo:
                runpy.run_module("accelerate.commands.env", run_name="__main__")
    finally:
        sys.argv = saved
    return excinfo.value.code


def write_config(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("distributed_type: 'NO'\nmixed_precision: 'no'\n", encoding="utf-8", newline="\n")
    return str(path)


def test_program_prints_report_for_config_file_and_exits_zero(tmp_path, capsys):
    code = run_program(["--config_file", write_config(tmp_path)])
    assert code == 0

    captured = capsys.readouterr()
    assert captured.err == ""
    out = captured.out
    assert out.startswith(BANNER)
    lines = out.removeprefix(BANNER).split("\n")
    assert lines[-1] == ""
    lines = lines[:-1]

    assert lines[0] == f"- `Accelerate` version: {accelerate.__version__}"
    assert lines[1] == f"- Platform: {platform.platform()}"
    assert lines[2].startswith("- `accelerate` bash location: ")
    assert lines[3] == f"- Python version: {platform.python_version()}"
    assert lines[4].startswith("- Numpy version: ")
    assert lines[5].startswith("- PyTorch version: ")
    assert lines[6].startswith("- PyTorch accelerator: ")
    assert lines[7].startswith("- System RAM: ")
    assert lines[7].endswith(" GB")

    header = lines.index("- `Accelerate` config passed:")
    # Eight fixed entries and at most one that describes the device come first.
    assert header in (8, 9)
    below = header + 1
    assert lines[below:] == MINIMAL_CONFIG_LINES


def test_program_without_options_reports_default_config(capsys):
    code = run_program([])
    assert code == 0

    out = capsys.readouterr().out
    assert out.startswith(BANNER)
    lines = out.removeprefix(BANNER).split("\n")
    assert lines[0] == f"- `Accelerate` version: {accelerate.__version__}"
    assert "- `Accelerate` default config:" in lines
    assert "- `Accelerate` config passed:" not in lines
    header = lines.index("- `Accelerate` default config:")
    assert header in (8, 9)
    # A tab starts every line below the header: the entries of the default
    # configuration, or the note that there is none.
    assert lines[-1] == ""
    first = header + 1
    below = lines[first:-1]
    assert len(below) >= 1
    assert all(line.startswith("\t") for line in below)


def test_program_reports_missing_bash_location(monkeypatch, tmp_path, capsys):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    config = write_config(tmp_path)
    monkeypatch.setenv("PATH", str(empty_dir))

    code = run_program(["--config_file", config])

    assert code == 0
    assert "\n- `accelerate` bash location: Not found\n" in capsys.readouterr().out


def test_program_reports_bash_location_on_path(monkeypatch, tmp_path, capsys):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    executable = bin_dir / "accelerate"
    executable.write_text("#!/bin/sh\n", encoding="utf-8", newline="\n")
    executable.chmod(0o755)
    config = write_config(tmp_path)
    monkeypatch.setenv("PATH", str(bin_dir))

    code = run_program(["--config_file", config])

    assert code == 0
    found = os.path.join(str(bin_dir), "accelerate")
    assert f"\n- `accelerate` bash location: {found}\n" in capsys.readouterr().out


def test_program_help_shows_config_file_option(monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", "200")
    code = run_program(["--help"])
    assert code == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out.startswith("usage: Accelerate env command")
    assert "--config_file" in captured.out
    assert "The config file to use for the default values in the launching script." in captured.out
    # Help is all that is printed: no report follows it.
    assert "Copy-and-paste" not in captured.out


def test_program_refuses_unknown_option(capsys):
    code = run_program(["--no_such_option"])
    assert code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "unrecognized arguments: --no_such_option" in captured.err


def test_program_fails_for_missing_config_file(tmp_path, capsys):
    missing = str(tmp_path / "missing.yaml")
    saved = sys.argv
    sys.argv = ["env.py", "--config_file", missing]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with pytest.raises(FileNotFoundError) as excinfo:
                runpy.run_module("accelerate.commands.env", run_name="__main__")
    finally:
        sys.argv = saved
    assert f"The passed configuration file `{missing}` does not exist." in str(excinfo.value)
    assert capsys.readouterr().out == ""


def test_program_runs_twice_with_same_output(tmp_path, capsys):
    config = write_config(tmp_path)
    assert run_program(["--config_file", config]) == 0
    first = capsys.readouterr().out
    assert run_program(["--config_file", config]) == 0
    second = capsys.readouterr().out
    assert first == second
    assert first.endswith("\n".join(MINIMAL_CONFIG_LINES) + "\n")
