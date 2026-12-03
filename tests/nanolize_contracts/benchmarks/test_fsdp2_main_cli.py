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

"""Tests of the command line of the program benchmarks/fsdp2/main.py.

The program is run the way ``python benchmarks/fsdp2/main.py`` runs it: as ``__main__``,
with its own directory first on the module search path.  The benchmark itself needs
several accelerators and downloads a model, so only its command line is tested.
"""

import pathlib
import runpy
import sys

import pytest


PROGRAM = pathlib.Path(__file__).resolve().parents[3] / "benchmarks" / "fsdp2" / "main.py"
OPTIONS = ("--output_dir", "--save_memory_snapshot", "--batch_size", "--block_size", "--dataset_fraction")


def run_program(*arguments):
    directory = str(PROGRAM.parent)
    saved_argv = sys.argv
    known = set(sys.modules)
    sys.argv = [str(PROGRAM), *arguments]
    sys.path.insert(0, directory)
    try:
        runpy.run_path(str(PROGRAM), run_name="__main__")
    finally:
        sys.argv = saved_argv
        sys.path.remove(directory)
        # The helper modules that lie beside the program are loaded anew by the next run.
        for name in sorted(set(sys.modules) - known):
            location = getattr(sys.modules[name], "__file__", None)
            if location and pathlib.Path(location).parent == PROGRAM.parent:
                sys.modules.pop(name)


def test_help_lists_the_options(capsys):
    with pytest.raises(SystemExit) as caught:
        run_program("--help")

    assert caught.value.code == 0
    captured = capsys.readouterr()
    text = " ".join(captured.out.split())
    for option in OPTIONS:
        assert option in text
    assert "Directory to save the benchmarking results." in text
    assert "Batch size for the training loop." in text
    assert "The maximum sequence length to use with the model." in text
    assert "Fraction of the dataset to use." in text
    # Help is all the program does then: no result of a benchmark is reported.
    assert "Results for" not in captured.out


def test_help_wins_over_other_arguments(capsys):
    with pytest.raises(SystemExit) as caught:
        run_program("--batch_size", "4", "--save_memory_snapshot", "-h")

    assert caught.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    for option in OPTIONS:
        assert option in text


@pytest.mark.parametrize(
    "arguments, message",
    [
        (["--batch_size", "two"], "error: argument --batch_size: invalid int value: 'two'"),
        (["--batch_size", "2.5"], "error: argument --batch_size: invalid int value: '2.5'"),
        (["--block_size", "long"], "error: argument --block_size: invalid int value: 'long'"),
        (["--dataset_fraction", "half"], "error: argument --dataset_fraction: invalid float value: 'half'"),
        (["--batch_size"], "error: argument --batch_size: expected one argument"),
        (["--output_dir"], "error: argument --output_dir: expected one argument"),
        # --save_memory_snapshot is a flag and takes no value.
        (["--save_memory_snapshot", "yes"], "error: unrecognized arguments: yes"),
        (["--no_such_option"], "error: unrecognized arguments: --no_such_option"),
        (["positional"], "error: unrecognized arguments: positional"),
    ],
)
def test_bad_command_lines_exit_with_status_two(capsys, arguments, message):
    with pytest.raises(SystemExit) as caught:
        run_program(*arguments)

    assert caught.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert message in captured.err


def test_bad_command_line_after_help_still_fails(capsys):
    with pytest.raises(SystemExit) as first:
        run_program("--help")
    assert first.value.code == 0
    capsys.readouterr()

    with pytest.raises(SystemExit) as second:
        run_program("--block_size", "x")
    assert second.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error: argument --block_size: invalid int value: 'x'" in captured.err
