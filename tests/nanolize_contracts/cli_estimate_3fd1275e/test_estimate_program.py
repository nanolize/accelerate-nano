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
"""The program src/accelerate/commands/estimate.py, run as a user runs it."""

import runpy
import sys
from pathlib import Path

import pytest


PROGRAM = Path(__file__).resolve().parents[3] / "src" / "accelerate" / "commands" / "estimate.py"


def run_program(arguments):
    """Runs the program with `arguments` and returns its exit status (None when it returns)."""
    saved = sys.argv
    sys.argv = ["estimate.py"] + list(arguments)
    try:
        runpy.run_path(str(PROGRAM), run_name="__main__")
    except SystemExit as exit_:
        return exit_.code
    finally:
        sys.argv = saved
    return None


def test_help_lists_the_options(monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", "200")
    assert run_program(["--help"]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    text = " ".join(captured.out.split())
    assert text.startswith("usage: estimate.py")
    assert "Model size estimator for fitting a model onto device(e.g. cuda, xpu) memory." in text
    assert "model_name The model name on the Hugging Face Hub." in text
    assert "--library_name {timm,transformers}" in text
    assert "--dtypes {float32,float16,int8,int4} [{float32,float16,int8,int4} ...]" in text
    assert "--trust_remote_code" in text
    assert (
        "The library the model has an integration with, such as `transformers`, needed only if this"
        " information is not stored on the Hub." in text
    )
    assert "The dtypes to use for the model, must be one (or many) of `float32`, `float16`, `int8`, and `int4`" in text
    assert (
        "Whether or not to allow for custom models defined on the Hub in their own modeling files. This flag"
        " should only be used for repositories you trust and in which you have read the code, as it will"
        " execute code present on the Hub on your local machine." in text
    )


def test_short_help_flag_prints_the_same_help(monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", "200")
    assert run_program(["--help"]) == 0
    long_help = capsys.readouterr().out
    assert run_program(["-h"]) == 0
    short_help = capsys.readouterr().out
    assert "--dtypes" in long_help
    assert short_help == long_help


def test_help_wins_over_other_arguments(monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", "200")
    assert run_program(["some/model", "--dtypes", "int8", "--help"]) == 0
    captured = capsys.readouterr()
    assert "--trust_remote_code" in captured.out
    assert captured.err == ""


@pytest.mark.parametrize(
    "arguments, named",
    [
        ([], "model_name"),
        (["m", "--dtypes", "float64"], "float64"),
        (["m", "--dtypes"], "--dtypes"),
        (["m", "--library_name", "diffusers"], "diffusers"),
        (["m", "--library_name"], "--library_name"),
        (["m", "--bogus"], "--bogus"),
    ],
)
def test_rejected_command_line_exits_with_status_2(arguments, named, monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", "200")
    assert run_program(arguments) == 2
    captured = capsys.readouterr()
    # Nothing of a table is printed, and the usage and the reason go to standard error.
    assert captured.out == ""
    assert captured.err.startswith("usage: estimate.py")
    assert "--library_name" in captured.err
    assert "--dtypes" in captured.err
    assert "--trust_remote_code" in captured.err
    assert named in captured.err.splitlines()[-1]


def test_refused_dtype_names_the_accepted_ones(monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", "200")
    assert run_program(["m", "--dtypes", "float32", "double"]) == 2
    reason = capsys.readouterr().err.splitlines()[-1]
    assert "--dtypes" in reason
    assert "double" in reason
    for dtype in ("float32", "float16", "int8", "int4"):
        assert dtype in reason


def test_refused_library_names_the_accepted_ones(monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", "200")
    assert run_program(["m", "--library_name", "keras"]) == 2
    reason = capsys.readouterr().err.splitlines()[-1]
    assert "--library_name" in reason
    assert "keras" in reason
    assert "timm" in reason
    assert "transformers" in reason


@pytest.mark.parametrize(
    "arguments",
    [
        # A name with more than one slash is no Hub repo id: it is refused before the Hub is asked.
        ["org/sub/model"],
        ["org/sub/model", "--dtypes", "float32"],
        ["org/sub/model", "--library_name", "transformers", "--trust_remote_code"],
        ["org/sub/model", "--library-name", "timm"],
        # Characters a repo id cannot hold.
        ["not a repo id!"],
    ],
)
def test_name_that_is_no_repo_id_raises_value_error_and_prints_no_table(arguments, capsys):
    with pytest.raises(ValueError):
        run_program(arguments)
    assert capsys.readouterr().out == ""


def test_runs_in_sequence_are_independent(monkeypatch, capsys):
    # A failed run does not change what the next run accepts.
    monkeypatch.setenv("COLUMNS", "200")
    assert run_program(["m", "--dtypes", "float64"]) == 2
    capsys.readouterr()
    with pytest.raises(ValueError):
        run_program(["org/sub/model"])
    assert capsys.readouterr().out == ""
    assert run_program(["--help"]) == 0
    assert "--dtypes {float32,float16,int8,int4}" in " ".join(capsys.readouterr().out.split())
