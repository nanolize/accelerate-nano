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

"""Command lines of the top-level example programs.

Every program is run the way a user runs it, as ``__main__`` with ``sys.argv`` set, and the tests assert on what it
prints, on the status it exits with and on the errors it words itself.  Nothing here needs the network: every command
line ends before a model or a data set is fetched.
"""

import re
import runpy
import sys
from pathlib import Path

import pytest


def find_examples():
    for parent in Path(__file__).resolve().parents:
        if (parent / "examples" / "nlp_example.py").is_file():
            return parent / "examples"
    return Path("examples").resolve()


def run_program(name, arguments, capsys):
    """Runs an example as a program and returns (exit status, stdout, stderr)."""
    path = find_examples() / name
    saved = sys.argv
    sys.argv = [str(path)] + [str(argument) for argument in arguments]
    status = None
    try:
        try:
            runpy.run_path(str(path), run_name="__main__")
        except SystemExit as exit_:
            status = exit_.code
    finally:
        sys.argv = saved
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


MIXED = "[--mixed_precision {no,fp16,bf16,fp8}]"

HELP_CASES = [
    ("nlp_example.py", {"-h", "--mixed_precision", "--cpu"}),
    ("cv_example.py", {"-h", "--data_dir", "--mixed_precision", "--cpu"}),
    (
        "complete_nlp_example.py",
        {
            "-h",
            "--mixed_precision",
            "--cpu",
            "--checkpointing_steps",
            "--resume_from_checkpoint",
            "--use_stateful_dataloader",
            "--with_tracking",
            "--output_dir",
            "--project_dir",
        },
    ),
    (
        "complete_cv_example.py",
        {
            "-h",
            "--data_dir",
            "--fp16",
            "--mixed_precision",
            "--cpu",
            "--checkpointing_steps",
            "--output_dir",
            "--resume_from_checkpoint",
            "--use_stateful_dataloader",
            "--with_tracking",
            "--project_dir",
        },
    ),
]


@pytest.mark.parametrize("name,expected", HELP_CASES, ids=[case[0] for case in HELP_CASES])
def test_help_lists_exactly_the_options_and_exits_zero(name, expected, capsys):
    status, out, err = run_program(name, ["--help"], capsys)
    assert status == 0
    assert err == ""
    usage = usage_of(out)
    assert usage.startswith(f"usage: {name} [-h] ")
    assert options_of(out) == expected
    assert MIXED in usage
    assert "\n\nSimple example of training script.\n\n" in out
    # each option is also described below the usage
    described = out.split("\n\n", 2)[2]
    for option in expected - {"-h"}:
        assert re.search(rf"^  {option}\b", described, flags=re.M), option
    assert re.search(r"^  -h, --help +show this help message and exit$", described, flags=re.M)
    assert re.search(r"^  --cpu +If passed, will train on the CPU\.$", described, flags=re.M)


def test_short_help_flag_prints_the_same_as_long(capsys):
    long_ = run_program("nlp_example.py", ["--help"], capsys)
    short = run_program("nlp_example.py", ["-h"], capsys)
    assert short == long_
    assert short[0] == 0
    assert short[1] == (
        "usage: nlp_example.py [-h] [--mixed_precision {no,fp16,bf16,fp8}] [--cpu]\n"
        "\n"
        "Simple example of training script.\n"
        "\n"
        "options:\n"
        "  -h, --help            show this help message and exit\n"
        "  --mixed_precision {no,fp16,bf16,fp8}\n"
        "                        Whether to use mixed precision. Choosebetween fp16 and bf16 (bfloat16). Bf16 requires"
        " PyTorch >= 1.10.and an Nvidia Ampere GPU.\n"
        "  --cpu                 If passed, will train on the CPU.\n"
    )


def test_data_dir_usage_shows_it_required_with_a_value(capsys):
    status, out, err = run_program("cv_example.py", ["--help"], capsys)
    assert status == 0
    assert usage_of(out) == (
        "usage: cv_example.py [-h] --data_dir DATA_DIR [--mixed_precision {no,fp16,bf16,fp8}] [--cpu]"
    )
    assert re.search(r"^  --data_dir DATA_DIR +The data folder on disk\.$", out, flags=re.M)
    status, out, err = run_program("complete_cv_example.py", ["--help"], capsys)
    assert status == 0
    assert usage_of(out).startswith("usage: complete_cv_example.py [-h] --data_dir DATA_DIR [--fp16] ")
    assert re.search(r"^  --fp16 +If passed, will use FP16 training\.$", out, flags=re.M)


@pytest.mark.parametrize("name", ["cv_example.py", "complete_cv_example.py"])
def test_cv_programs_refuse_to_run_without_data_dir(name, capsys):
    status, out, err = run_program(name, ["--cpu"], capsys)
    assert status == 2
    assert out == ""
    assert err.startswith(f"usage: {name} [-h] --data_dir DATA_DIR ")
    assert err.endswith(f"{name}: error: the following arguments are required: --data_dir\n")


@pytest.mark.parametrize("name", [case[0] for case in HELP_CASES])
def test_unknown_option_is_refused_with_status_two(name, capsys):
    arguments = ["--cpu", "--no_such_option"]
    if "cv" in name:
        arguments = ["--data_dir", "nowhere"] + arguments
    status, out, err = run_program(name, arguments, capsys)
    assert status == 2
    assert out == ""
    assert err.startswith(f"usage: {name} [-h] ")
    assert err.endswith(f"{name}: error: unrecognized arguments: --no_such_option\n")


@pytest.mark.parametrize("name", [case[0] for case in HELP_CASES])
def test_mixed_precision_accepts_only_its_four_choices(name, capsys):
    prefix = ["--data_dir", "nowhere"] if "cv" in name else []
    status, out, err = run_program(name, prefix + ["--mixed_precision", "fp32"], capsys)
    assert status == 2
    assert out == ""
    last = err.splitlines()[-1]
    assert last.startswith(f"{name}: error: argument --mixed_precision: invalid choice: 'fp32'")
    for choice in ("no", "fp16", "bf16", "fp8"):
        assert choice in last.split("invalid choice: 'fp32'")[1]
        # a listed choice passes: the only complaint left is the option the program does not have
        status, out, err = run_program(name, prefix + ["--mixed_precision", choice, "--no_such_option"], capsys)
        assert status == 2
        assert err.endswith(f"{name}: error: unrecognized arguments: --no_such_option\n")
        assert "invalid choice" not in err


def test_mixed_precision_needs_a_value(capsys):
    status, out, err = run_program("nlp_example.py", ["--mixed_precision"], capsys)
    assert status == 2
    assert out == ""
    assert err.endswith("nlp_example.py: error: argument --mixed_precision: expected one argument\n")


def test_cpu_is_a_flag_without_a_value(capsys):
    status, out, err = run_program("nlp_example.py", ["--cpu=yes"], capsys)
    assert status == 2
    assert out == ""
    assert err.endswith("nlp_example.py: error: argument --cpu: ignored explicit argument 'yes'\n")
    status, out, err = run_program("nlp_example.py", ["--cpu", "yes"], capsys)
    assert status == 2
    assert err.endswith("nlp_example.py: error: unrecognized arguments: yes\n")


@pytest.mark.parametrize("name", ["complete_nlp_example.py", "complete_cv_example.py"])
@pytest.mark.parametrize("flag", ["--use_stateful_dataloader", "--with_tracking"])
def test_complete_examples_flags_take_no_value(name, flag, capsys):
    prefix = ["--data_dir", "nowhere"] if "cv" in name else []
    status, out, err = run_program(name, prefix + [f"{flag}=1"], capsys)
    assert status == 2
    assert out == ""
    assert err.endswith(f"{name}: error: argument {flag}: ignored explicit argument '1'\n")


@pytest.mark.parametrize("name", ["complete_nlp_example.py", "complete_cv_example.py"])
@pytest.mark.parametrize(
    "option", ["--checkpointing_steps", "--output_dir", "--resume_from_checkpoint", "--project_dir"]
)
def test_complete_examples_valued_options_need_one_value(name, option, capsys):
    prefix = ["--data_dir", "nowhere"] if "cv" in name else []
    status, out, err = run_program(name, prefix + [option], capsys)
    assert status == 2
    assert out == ""
    assert err.endswith(f"{name}: error: argument {option}: expected one argument\n")


@pytest.mark.parametrize("value", ["sometimes", "1.5", "-3", "Epoch", ""])
@pytest.mark.parametrize("name", ["complete_nlp_example.py", "complete_cv_example.py"])
def test_checkpointing_steps_must_be_a_number_or_epoch(name, value, tmp_path, capsys):
    arguments = ["--cpu", f"--checkpointing_steps={value}"]
    if "cv" in name:
        arguments += ["--data_dir", str(tmp_path / "missing")]
    with pytest.raises(ValueError) as raised:
        run_program(name, arguments, capsys)
    assert str(raised.value) == (
        f"Argument `checkpointing_steps` must be either a number or `epoch`. `{value}` passed."
    )


@pytest.mark.parametrize("arguments", [[], ["--checkpointing_steps", "epoch"], ["--checkpointing_steps", "100"]])
def test_complete_cv_example_reads_the_data_folder_after_valid_checkpointing_steps(arguments, tmp_path, capsys):
    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError) as raised:
        run_program("complete_cv_example.py", ["--cpu", "--data_dir", missing] + arguments, capsys)
    assert raised.value.filename == str(missing)
    assert list(tmp_path.iterdir()) == []


def test_cv_example_reads_the_data_folder_it_is_given(tmp_path, capsys):
    missing = tmp_path / "pets"
    with pytest.raises(FileNotFoundError) as raised:
        run_program("cv_example.py", ["--cpu", "--data_dir", missing], capsys)
    assert raised.value.filename == str(missing)
    # a file is no folder either
    plain = tmp_path / "pets.jpg"
    plain.write_bytes(b"")
    with pytest.raises(NotADirectoryError) as raised:
        run_program("cv_example.py", ["--cpu", "--data_dir", plain], capsys)
    assert raised.value.filename == str(plain)
