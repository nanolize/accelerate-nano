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

"""Command lines of the ``examples/torch_native_parallelism`` programs that run without extra packages.

Each program is run the way a user runs it, as ``__main__`` with ``sys.argv`` set.  ``python path/to/program.py``
puts the folder of the program first on ``sys.path``, which is where these programs find their ``utils`` helper
module, so the runner below does the same for the time of the call.
"""

import re
import runpy
import sys
from pathlib import Path

import pytest


def find_folder():
    for parent in Path(__file__).resolve().parents:
        if (parent / "examples" / "torch_native_parallelism" / "nd_parallel.py").is_file():
            return parent / "examples" / "torch_native_parallelism"
    return Path("examples", "torch_native_parallelism").resolve()


def run_program(name, arguments, capsys):
    """Runs an example as a program and returns (exit status, stdout, stderr)."""
    folder = find_folder()
    path = folder / name
    saved_argv = sys.argv
    saved_path = list(sys.path)
    saved_utils = sys.modules.pop("utils", None)
    sys.argv = [str(path)] + [str(argument) for argument in arguments]
    sys.path.insert(0, str(folder))
    status = None
    try:
        try:
            runpy.run_path(str(path), run_name="__main__")
        except SystemExit as exit_:
            status = exit_.code
    finally:
        sys.argv = saved_argv
        sys.path[:] = saved_path
        sys.modules.pop("utils", None)
        if saved_utils is not None:
            sys.modules.update(utils=saved_utils)
    captured = capsys.readouterr()
    return status, captured.out, captured.err


def usage_of(text):
    """The usage paragraph of a help or an error text, on one line."""
    assert text.startswith("usage: ")
    return " ".join(text.split("\n\n")[0].split())


def options_of(text):
    return set(re.findall(r"(?<![\w-])--?[A-Za-z][\w-]*", usage_of(text)))


@pytest.fixture(autouse=True)
def wide_terminal(monkeypatch):
    # argparse wraps to the width of the terminal: fix it so that no option is split over two lines
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setenv("LINES", "50")


ND_PARALLEL = {
    "--dp-replicate-size": "DP_REPLICATE_SIZE",
    "--dp-shard-size": "DP_SHARD_SIZE",
    "--tp-size": "TP_SIZE",
    "--cp-size": "CP_SIZE",
    "--sequence-length": "SEQUENCE_LENGTH",
    "--num-steps": "NUM_STEPS",
    "--save-dir": "SAVE_DIR",
    "--checkpoint-frequency": "CHECKPOINT_FREQUENCY",
    "--model-name": "MODEL_NAME",
}
ND_PARALLEL_INTEGERS = [
    "--dp-replicate-size",
    "--dp-shard-size",
    "--tp-size",
    "--cp-size",
    "--sequence-length",
    "--num-steps",
    "--checkpoint-frequency",
]

TRAINER = {
    "--sequence-length": "SEQUENCE_LENGTH",
    "--checkpoint-frequency": "CHECKPOINT_FREQUENCY",
    "--model-name": "MODEL_NAME",
    "--save-dir": "SAVE_DIR",
    "--device-type": "DEVICE_TYPE",
}
TRAINER_INTEGERS = ["--sequence-length", "--checkpoint-frequency"]

CASES = [("nd_parallel.py", ND_PARALLEL), ("nd_parallel_trainer.py", TRAINER)]


@pytest.mark.parametrize("name,options", CASES, ids=[case[0] for case in CASES])
def test_help_lists_exactly_the_options_and_exits_zero(name, options, capsys):
    status, out, err = run_program(name, ["--help"], capsys)
    assert status == 0
    assert err == ""
    usage = usage_of(out)
    assert usage.startswith(f"usage: {name} [-h] ")
    assert options_of(out) == {"-h"} | set(options)
    described = out.split("\n\n", 1)[1]
    assert re.search(r"^  -h, --help +show this help message and exit$", described, flags=re.M)
    for option, value in options.items():
        # every option takes one value and none is required
        assert f"[{option} {value}]" in usage
        assert re.search(rf"^  {option} {value}$", described, flags=re.M), option
    assert run_program(name, ["-h"], capsys) == (status, out, err)


def test_nd_parallel_usage_line(capsys):
    status, out, err = run_program("nd_parallel.py", ["--help"], capsys)
    assert status == 0
    assert usage_of(out) == (
        "usage: nd_parallel.py [-h] [--dp-replicate-size DP_REPLICATE_SIZE] [--dp-shard-size DP_SHARD_SIZE]"
        " [--tp-size TP_SIZE] [--cp-size CP_SIZE] [--sequence-length SEQUENCE_LENGTH] [--num-steps NUM_STEPS]"
        " [--save-dir SAVE_DIR] [--checkpoint-frequency CHECKPOINT_FREQUENCY] [--model-name MODEL_NAME]"
    )


def test_nd_parallel_trainer_usage_line(capsys):
    status, out, err = run_program("nd_parallel_trainer.py", ["--help"], capsys)
    assert status == 0
    assert usage_of(out) == (
        "usage: nd_parallel_trainer.py [-h] [--sequence-length SEQUENCE_LENGTH]"
        " [--checkpoint-frequency CHECKPOINT_FREQUENCY] [--model-name MODEL_NAME] [--save-dir SAVE_DIR]"
        " [--device-type DEVICE_TYPE]"
    )


@pytest.mark.parametrize("name,options", CASES, ids=[case[0] for case in CASES])
def test_unknown_option_is_refused_with_status_two(name, options, capsys):
    status, out, err = run_program(name, ["--no-such-option"], capsys)
    assert status == 2
    assert out == ""
    assert err.startswith(f"usage: {name} [-h] ")
    assert err.endswith(f"{name}: error: unrecognized arguments: --no-such-option\n")
    # the names are written with dashes: the same name with underscores is no option
    status, out, err = run_program(name, ["--sequence_length", "8"], capsys)
    assert status == 2
    assert err.endswith(f"{name}: error: unrecognized arguments: --sequence_length 8\n")


@pytest.mark.parametrize("name,options", CASES, ids=[case[0] for case in CASES])
def test_every_option_needs_one_value(name, options, capsys):
    for option in options:
        status, out, err = run_program(name, [option], capsys)
        assert status == 2
        assert out == ""
        assert err.endswith(f"{name}: error: argument {option}: expected one argument\n")


@pytest.mark.parametrize(
    "name,option",
    [("nd_parallel.py", option) for option in ND_PARALLEL_INTEGERS]
    + [("nd_parallel_trainer.py", option) for option in TRAINER_INTEGERS],
)
def test_integer_options_refuse_what_is_no_integer(name, option, capsys):
    for value in ("many", "1.5", ""):
        status, out, err = run_program(name, [option, value], capsys)
        assert status == 2
        assert out == ""
        assert err.endswith(f"{name}: error: argument {option}: invalid int value: {value!r}\n")
    # integers pass, zero and a negative one too: the only complaint left is the option the program does not have
    for value in ("2", "0", "-1"):
        status, out, err = run_program(name, [f"{option}={value}", "--no-such-option"], capsys)
        assert status == 2
        assert err.endswith(f"{name}: error: unrecognized arguments: --no-such-option\n")
        assert "invalid int value" not in err


@pytest.mark.parametrize(
    "name,option",
    [
        ("nd_parallel.py", "--save-dir"),
        ("nd_parallel.py", "--model-name"),
        ("nd_parallel_trainer.py", "--save-dir"),
        ("nd_parallel_trainer.py", "--model-name"),
        ("nd_parallel_trainer.py", "--device-type"),
    ],
)
def test_text_options_take_any_text(name, option, capsys):
    for value in ("12", "some/where", "not a number"):
        status, out, err = run_program(name, [option, value, "--no-such-option"], capsys)
        assert status == 2
        assert out == ""
        assert err.endswith(f"{name}: error: unrecognized arguments: --no-such-option\n")


def test_help_wins_over_other_options_and_saves_nothing(tmp_path, capsys):
    plain = run_program("nd_parallel.py", ["--help"], capsys)
    arguments = ["--save-dir", tmp_path / "out", "--num-steps", "1", "--help"]
    status, out, err = run_program("nd_parallel.py", arguments, capsys)
    assert (status, out, err) == plain
    assert status == 0
    assert out.startswith("usage: nd_parallel.py [-h] ")
    # asking for help trains nothing and saves nothing
    assert list(tmp_path.iterdir()) == []
