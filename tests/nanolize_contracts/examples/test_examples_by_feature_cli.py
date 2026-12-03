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

"""Command lines of the ``examples/by_feature`` programs.

Every program is run the way a user runs it, as ``__main__`` with ``sys.argv`` set, and the tests assert on what it
prints, on the status it exits with and on the errors it words itself.  Nothing here needs the network: every command
line ends before a model or a data set is fetched.
"""

import re
import runpy
import sys
from pathlib import Path

import pytest


def find_by_feature():
    for parent in Path(__file__).resolve().parents:
        if (parent / "examples" / "by_feature" / "checkpointing.py").is_file():
            return parent / "examples" / "by_feature"
    return Path("examples", "by_feature").resolve()


def run_program(name, arguments, capsys):
    """Runs an example as a program and returns (exit status, stdout, stderr)."""
    path = find_by_feature() / name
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
COMMON = {"-h", "--mixed_precision", "--cpu"}

# program -> the options that it has beside the common ones, and what it needs to get past its required options
PROGRAMS = {
    "automatic_gradient_accumulation.py": (set(), []),
    "checkpointing.py": (
        {"--checkpointing_steps", "--output_dir", "--resume_from_checkpoint", "--use_stateful_dataloader"},
        [],
    ),
    "cross_validation.py": ({"--num_folds"}, []),
    "ddp_comm_hook.py": ({"--ddp_comm_hook", "--ddp_comm_wrapper"}, []),
    "early_stopping.py": (set(), []),
    "fsdp_with_peak_mem_tracking.py": (
        {
            "--checkpointing_steps",
            "--resume_from_checkpoint",
            "--with_tracking",
            "--output_dir",
            "--logging_dir",
            "--model_name_or_path",
        },
        ["--model_name_or_path", "some-model"],
    ),
    "gradient_accumulation.py": ({"--gradient_accumulation_steps"}, []),
    "gradient_accumulation_for_autoregressive_models.py": (
        {"--gradient_accumulation_steps", "--per_device_batch_size", "--with_wandb_tracking"},
        [],
    ),
    "local_sgd.py": ({"--gradient_accumulation_steps", "--local_sgd_steps"}, []),
    "memory.py": (set(), []),
    "multi_process_metrics.py": (set(), []),
    "profiler.py": ({"--record_shapes", "--profile_memory", "--with_flops", "--output_trace_dir"}, []),
    "schedule_free.py": (set(), []),
    "tracking.py": ({"--with_tracking", "--project_dir"}, []),
}

NAMES = sorted(PROGRAMS)

INTEGER_OPTIONS = [
    ("cross_validation.py", "--num_folds"),
    ("gradient_accumulation.py", "--gradient_accumulation_steps"),
    ("gradient_accumulation_for_autoregressive_models.py", "--gradient_accumulation_steps"),
    ("gradient_accumulation_for_autoregressive_models.py", "--per_device_batch_size"),
    ("local_sgd.py", "--gradient_accumulation_steps"),
    ("local_sgd.py", "--local_sgd_steps"),
]

FLAGS = [
    ("checkpointing.py", "--use_stateful_dataloader"),
    ("fsdp_with_peak_mem_tracking.py", "--with_tracking"),
    ("gradient_accumulation_for_autoregressive_models.py", "--with_wandb_tracking"),
    ("profiler.py", "--record_shapes"),
    ("profiler.py", "--profile_memory"),
    ("profiler.py", "--with_flops"),
    ("tracking.py", "--with_tracking"),
]

VALUED_OPTIONS = [
    ("checkpointing.py", "--checkpointing_steps"),
    ("checkpointing.py", "--output_dir"),
    ("checkpointing.py", "--resume_from_checkpoint"),
    ("fsdp_with_peak_mem_tracking.py", "--checkpointing_steps"),
    ("fsdp_with_peak_mem_tracking.py", "--resume_from_checkpoint"),
    ("fsdp_with_peak_mem_tracking.py", "--output_dir"),
    ("fsdp_with_peak_mem_tracking.py", "--logging_dir"),
    ("fsdp_with_peak_mem_tracking.py", "--model_name_or_path"),
    ("profiler.py", "--output_trace_dir"),
    ("tracking.py", "--project_dir"),
]


@pytest.mark.parametrize("name", NAMES)
def test_help_lists_exactly_the_options_and_exits_zero(name, capsys):
    status, out, err = run_program(name, ["--help"], capsys)
    assert status == 0
    assert err == ""
    usage = usage_of(out)
    assert usage.startswith(f"usage: {name} [-h] ")
    expected = COMMON | PROGRAMS[name][0]
    assert options_of(out) == expected
    assert MIXED in usage
    assert "[--cpu]" in usage
    assert "\n\nSimple example of training script.\n\n" in out
    # each option is also described below the usage
    described = out.split("\n\n", 2)[2]
    for option in expected - {"-h"}:
        assert re.search(rf"^  {option}\b", described, flags=re.M), option
    assert re.search(r"^  -h, --help +show this help message and exit$", described, flags=re.M)
    assert re.search(r"^  --cpu +If passed, will train on the CPU\.$", described, flags=re.M)


def test_usage_lines_of_programs_with_their_own_options(capsys):
    expected = {
        "cross_validation.py": f"usage: cross_validation.py [-h] {MIXED} [--cpu] [--num_folds NUM_FOLDS]",
        "ddp_comm_hook.py": (
            f"usage: ddp_comm_hook.py [-h] {MIXED} [--ddp_comm_hook {{no,fp16,bf16,power_sgd,batched_power_sgd}}]"
            " [--ddp_comm_wrapper {no,fp16,bf16}] [--cpu]"
        ),
        "gradient_accumulation.py": (
            f"usage: gradient_accumulation.py [-h] {MIXED} [--gradient_accumulation_steps GRADIENT_ACCUMULATION_STEPS]"
            " [--cpu]"
        ),
        "local_sgd.py": (
            f"usage: local_sgd.py [-h] {MIXED} [--gradient_accumulation_steps GRADIENT_ACCUMULATION_STEPS]"
            " [--local_sgd_steps LOCAL_SGD_STEPS] [--cpu]"
        ),
        "profiler.py": (
            f"usage: profiler.py [-h] {MIXED} [--record_shapes] [--profile_memory] [--with_flops]"
            " [--output_trace_dir OUTPUT_TRACE_DIR] [--cpu]"
        ),
        "tracking.py": f"usage: tracking.py [-h] {MIXED} [--cpu] [--with_tracking] [--project_dir PROJECT_DIR]",
        "memory.py": f"usage: memory.py [-h] {MIXED} [--cpu]",
    }
    for name, usage in expected.items():
        status, out, err = run_program(name, ["-h"], capsys)
        assert status == 0
        assert usage_of(out) == usage


def test_help_describes_the_options_a_feature_adds(capsys):
    lines = {
        "cross_validation.py": r"  --num_folds NUM_FOLDS\s+The number of splits to perform across the dataset",
        "profiler.py": r"  --record_shapes +If passed, will record shapes for profiling\.",
        "tracking.py": (
            r"  --with_tracking +Whether to load in all available experiment trackers from the environment and use"
            r" them for logging\."
        ),
        "local_sgd.py": (
            r"  --local_sgd_steps LOCAL_SGD_STEPS\s+Number of local SGD steps or None to disable local SGD"
        ),
        "gradient_accumulation_for_autoregressive_models.py": (
            r"  --per_device_batch_size PER_DEVICE_BATCH_SIZE\s+The size of each minibatch"
        ),
        "ddp_comm_hook.py": (
            r"  --ddp_comm_wrapper \{no,fp16,bf16\}\s+DDP Communication wrapper to use\. Choose between `no`,"
            r" `fp16`, and `bf16`\."
        ),
    }
    for name, pattern in lines.items():
        status, out, err = run_program(name, ["--help"], capsys)
        assert status == 0
        assert re.search(rf"^{pattern}$", out, flags=re.M), name


@pytest.mark.parametrize("name", NAMES)
def test_unknown_option_is_refused_with_status_two(name, capsys):
    status, out, err = run_program(name, PROGRAMS[name][1] + ["--cpu", "--no_such_option"], capsys)
    assert status == 2
    assert out == ""
    assert err.startswith(f"usage: {name} [-h] ")
    assert err.endswith(f"{name}: error: unrecognized arguments: --no_such_option\n")


@pytest.mark.parametrize("name", NAMES)
def test_mixed_precision_accepts_only_its_four_choices(name, capsys):
    required = PROGRAMS[name][1]
    status, out, err = run_program(name, required + ["--mixed_precision", "fp32"], capsys)
    assert status == 2
    assert out == ""
    last = err.splitlines()[-1]
    assert last.startswith(f"{name}: error: argument --mixed_precision: invalid choice: 'fp32'")
    for choice in ("no", "fp16", "bf16", "fp8"):
        assert choice in last.split("invalid choice: 'fp32'")[1]
        # a listed choice passes: the only complaint left is the option the program does not have
        status, out, err = run_program(name, required + ["--mixed_precision", choice, "--no_such_option"], capsys)
        assert status == 2
        assert err.endswith(f"{name}: error: unrecognized arguments: --no_such_option\n")
        assert "invalid choice" not in err


@pytest.mark.parametrize("name,option", INTEGER_OPTIONS)
def test_integer_options_refuse_what_is_no_integer(name, option, capsys):
    for value in ("three", "2.5", ""):
        status, out, err = run_program(name, [option, value], capsys)
        assert status == 2
        assert out == ""
        assert err.endswith(f"{name}: error: argument {option}: invalid int value: {value!r}\n")
    status, out, err = run_program(name, [option], capsys)
    assert status == 2
    assert err.endswith(f"{name}: error: argument {option}: expected one argument\n")
    # integers pass, a negative one and zero too: the only complaint left is the option the program does not have
    for value in ("4", "0", "-1"):
        status, out, err = run_program(name, [f"{option}={value}", "--no_such_option"], capsys)
        assert status == 2
        assert err.endswith(f"{name}: error: unrecognized arguments: --no_such_option\n")
        assert "invalid int value" not in err


@pytest.mark.parametrize("name,flag", FLAGS)
def test_flags_take_no_value(name, flag, capsys):
    required = PROGRAMS[name][1]
    status, out, err = run_program(name, required + [f"{flag}=1"], capsys)
    assert status == 2
    assert out == ""
    assert err.endswith(f"{name}: error: argument {flag}: ignored explicit argument '1'\n")
    status, out, err = run_program(name, required + [flag, "--no_such_option"], capsys)
    assert status == 2
    assert err.endswith(f"{name}: error: unrecognized arguments: --no_such_option\n")


@pytest.mark.parametrize("name,option", VALUED_OPTIONS)
def test_valued_options_need_one_value(name, option, capsys):
    required = PROGRAMS[name][1]
    status, out, err = run_program(name, required + [option], capsys)
    assert status == 2
    assert out == ""
    assert err.endswith(f"{name}: error: argument {option}: expected one argument\n")
    status, out, err = run_program(name, required + [option, "value", "--no_such_option"], capsys)
    assert status == 2
    assert err.endswith(f"{name}: error: unrecognized arguments: --no_such_option\n")


def test_ddp_comm_hook_and_wrapper_have_their_own_choices(capsys):
    name = "ddp_comm_hook.py"
    for hook in ("no", "fp16", "bf16", "power_sgd", "batched_power_sgd"):
        status, out, err = run_program(name, ["--ddp_comm_hook", hook, "--no_such_option"], capsys)
        assert status == 2
        assert err.endswith(f"{name}: error: unrecognized arguments: --no_such_option\n")
    status, out, err = run_program(name, ["--ddp_comm_hook", "fp8"], capsys)
    assert status == 2
    assert out == ""
    assert err.splitlines()[-1].startswith(f"{name}: error: argument --ddp_comm_hook: invalid choice: 'fp8'")

    for wrapper in ("no", "fp16", "bf16"):
        status, out, err = run_program(name, ["--ddp_comm_wrapper", wrapper, "--no_such_option"], capsys)
        assert status == 2
        assert err.endswith(f"{name}: error: unrecognized arguments: --no_such_option\n")
    # what the hook takes, the wrapper does not
    for wrapper in ("power_sgd", "batched_power_sgd", "fp8"):
        status, out, err = run_program(name, ["--ddp_comm_hook", "power_sgd", "--ddp_comm_wrapper", wrapper], capsys)
        assert status == 2
        assert out == ""
        assert err.splitlines()[-1].startswith(
            f"{name}: error: argument --ddp_comm_wrapper: invalid choice: {wrapper!r}"
        )


def test_fsdp_example_requires_model_name_or_path(capsys):
    name = "fsdp_with_peak_mem_tracking.py"
    status, out, err = run_program(name, ["--cpu"], capsys)
    assert status == 2
    assert out == ""
    assert err.endswith(f"{name}: error: the following arguments are required: --model_name_or_path\n")
    status, out, err = run_program(name, ["--help"], capsys)
    assert status == 0
    assert usage_of(out).endswith(" --model_name_or_path MODEL_NAME_OR_PATH")
    assert re.search(
        r"^  --model_name_or_path MODEL_NAME_OR_PATH\s+Path to pretrained model or model identifier from"
        r" huggingface\.co/models\.$",
        out,
        flags=re.M,
    )


@pytest.mark.parametrize("value", ["sometimes", "1.5", "-3", "Epoch", ""])
def test_checkpointing_steps_must_be_a_number_or_epoch(value, capsys):
    with pytest.raises(ValueError) as raised:
        run_program("checkpointing.py", ["--cpu", f"--checkpointing_steps={value}"], capsys)
    assert str(raised.value) == (
        f"Argument `checkpointing_steps` must be either a number or `epoch`. `{value}` passed."
    )
