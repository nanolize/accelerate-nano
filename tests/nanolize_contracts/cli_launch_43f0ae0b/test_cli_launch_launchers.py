"""Validation, defaults and the process launchers of `accelerate launch`, with tiny scripts on the CPU."""

import json
import os
import sys

import pytest

from accelerate.commands.launch import (
    CHILD_STDERR_CHUNK_SIZE,
    CHILD_STDERR_TAIL_CHUNKS,
    launch_command,
    launch_command_parser,
    multi_gpu_launcher,
    simple_launcher,
)


# A script that writes what it was started with to the file named by its first argument.
REPORT_SCRIPT = (
    "import json, os, sys\n"
    "names = ['ACCELERATE_USE_CPU', 'ACCELERATE_MIXED_PRECISION', 'ACCELERATE_DYNAMO_BACKEND',\n"
    "         'ACCELERATE_DYNAMO_MODE', 'ACCELERATE_DYNAMO_USE_FULLGRAPH', 'ACCELERATE_DYNAMO_USE_DYNAMIC',\n"
    "         'ACCELERATE_DYNAMO_USE_REGIONAL_COMPILATION', 'ACCELERATE_DEBUG_MODE', 'ACCELERATE_CPU_AFFINITY',\n"
    "         'KMP_AFFINITY', 'KMP_BLOCKTIME', 'OMP_NUM_THREADS', 'MASTER_ADDR', 'MASTER_PORT',\n"
    "         'RANK', 'WORLD_SIZE']\n"
    "report = {'argv': sys.argv[1:], 'env': {n: os.environ[n] for n in names if n in os.environ}}\n"
    "target = sys.argv[1] + os.environ.get('RANK', '')\n"
    "with open(target, 'w', encoding='utf-8') as handle:\n"
    "    json.dump(report, handle)\n"
)

VARIABLES = [
    "ACCELERATE_USE_CPU",
    "ACCELERATE_MIXED_PRECISION",
    "ACCELERATE_DYNAMO_BACKEND",
    "ACCELERATE_DYNAMO_MODE",
    "ACCELERATE_DYNAMO_USE_FULLGRAPH",
    "ACCELERATE_DYNAMO_USE_DYNAMIC",
    "ACCELERATE_DYNAMO_USE_REGIONAL_COMPILATION",
    "ACCELERATE_DEBUG_MODE",
    "ACCELERATE_CPU_AFFINITY",
    "KMP_AFFINITY",
    "KMP_BLOCKTIME",
    "MASTER_ADDR",
    "MASTER_PORT",
    "RANK",
    "WORLD_SIZE",
]

EXPLICIT = [
    "--cpu",
    "--num_processes",
    "1",
    "--num_machines",
    "1",
    "--mixed_precision",
    "no",
    "--dynamo_backend",
    "no",
    "--num_cpu_threads_per_process",
    "1",
]

DEFAULTS_NOTICE = "The following values were not passed to `accelerate launch` and had defaults used instead:"


@pytest.fixture
def report_script(tmp_path, monkeypatch):
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    script = tmp_path / "report.py"
    script.write_text(REPORT_SCRIPT, encoding="utf-8")
    return script


def read_report(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def test_stderr_tail_bounds():
    assert CHILD_STDERR_CHUNK_SIZE == 8192
    assert CHILD_STDERR_TAIL_CHUNKS == 64
    # The parser of the same module still builds: the constants belong to a working launcher.
    assert launch_command_parser().parse_args(["train.py"]).training_script == "train.py"


@pytest.mark.parametrize(
    "flags",
    [
        ["--cpu", "--multi_gpu"],
        ["--multi_gpu", "--tpu"],
        ["--cpu", "--use_deepspeed"],
        ["--use_deepspeed", "--use_fsdp"],
        ["--cpu", "--multi_gpu", "--tpu", "--use_deepspeed", "--use_fsdp"],
    ],
)
def test_more_than_one_hardware_or_paradigm_is_refused(flags):
    args = launch_command_parser().parse_args([*flags, "train.py"])
    with pytest.raises(ValueError) as exc_info:
        launch_command(args)
    assert (
        str(exc_info.value)
        == "You can only use one of `--cpu`, `--multi_gpu`, `--tpu`, `--use_deepspeed`, `--use_fsdp` at a time."
    )


@pytest.mark.parametrize("count", ["1", "0", "-1"])
def test_multi_gpu_needs_two_processes(count):
    args = launch_command_parser().parse_args(["--multi_gpu", "--num_processes", count, "train.py"])
    with pytest.raises(ValueError) as exc_info:
        launch_command(args)
    assert str(exc_info.value) == "You need to use at least 2 processes to use `--multi_gpu`."


def test_parallelism_config_needs_fsdp():
    args = launch_command_parser().parse_args(["--cpu", "--use_parallelism_config", "train.py"])
    with pytest.raises(ValueError) as exc_info:
        launch_command(args)
    assert "You cannot use `--use_parallelism_config` without `--use_fsdp` and `--fsdp_version=2`." in str(
        exc_info.value
    )


def test_cpu_launch_fills_defaults_and_prepares_the_environment(report_script, tmp_path, caplog):
    out = tmp_path / "out.json"
    args = launch_command_parser().parse_args(["--cpu", str(report_script), str(out), "--lr", "0.1"])
    with caplog.at_level("WARNING"):
        launch_command(args)

    # The defaults are written into the arguments that were passed in.
    assert args.num_processes == 1
    assert args.num_machines == 1
    assert args.mixed_precision == "no"
    assert args.dynamo_backend == "no"
    assert args.num_cpu_threads_per_process == 1
    assert args.use_cpu is True
    assert args.multi_gpu is False
    assert args.debug is False

    report = read_report(out)
    assert report["argv"] == [str(out), "--lr", "0.1"]
    assert report["env"] == {
        "ACCELERATE_USE_CPU": "True",
        "ACCELERATE_MIXED_PRECISION": "no",
        "ACCELERATE_DYNAMO_BACKEND": "NO",
        "ACCELERATE_DYNAMO_MODE": "default",
        "ACCELERATE_DYNAMO_USE_FULLGRAPH": "False",
        "ACCELERATE_DYNAMO_USE_REGIONAL_COMPILATION": "False",
        "KMP_AFFINITY": "granularity=fine,compact,1,0",
        "KMP_BLOCKTIME": "1",
        "OMP_NUM_THREADS": "1",
    }
    # The launcher's own environment is left as it was.
    assert "ACCELERATE_USE_CPU" not in os.environ
    assert "KMP_AFFINITY" not in os.environ

    notices = [record.getMessage() for record in caplog.records if DEFAULTS_NOTICE in record.getMessage()]
    assert len(notices) == 1
    assert notices[0] == (
        DEFAULTS_NOTICE + "\n"
        "\t`--num_processes` was set to a value of `1`\n"
        "\t`--num_machines` was set to a value of `1`\n"
        "\t`--mixed_precision` was set to a value of `'no'`\n"
        "\t`--dynamo_backend` was set to a value of `'no'`\n"
        "To avoid this warning pass in values for each of the problematic parameters or run `accelerate config`."
    )


def test_explicit_values_are_kept_and_nothing_is_reported(report_script, tmp_path, caplog):
    out = tmp_path / "out.json"
    args = launch_command_parser().parse_args(
        [
            "--cpu",
            "--num_processes",
            "2",
            "--num_machines",
            "1",
            "--mixed_precision",
            "fp16",
            "--dynamo_backend",
            "inductor",
            "--dynamo_mode",
            "max-autotune",
            "--dynamo_use_fullgraph",
            "--dynamo_use_dynamic",
            "--dynamo_use_regional_compilation",
            "--num_cpu_threads_per_process",
            "3",
            "--enable_cpu_affinity",
            "--debug",
            "--main_process_port",
            "4321",
            str(report_script),
            str(out),
        ]
    )
    with caplog.at_level("WARNING"):
        launch_command(args)

    assert args.num_processes == 2
    assert args.mixed_precision == "fp16"
    assert args.dynamo_backend == "inductor"
    assert args.num_cpu_threads_per_process == 3
    assert read_report(out)["env"] == {
        "ACCELERATE_USE_CPU": "True",
        "ACCELERATE_MIXED_PRECISION": "fp16",
        "ACCELERATE_DYNAMO_BACKEND": "INDUCTOR",
        "ACCELERATE_DYNAMO_MODE": "max-autotune",
        "ACCELERATE_DYNAMO_USE_FULLGRAPH": "True",
        "ACCELERATE_DYNAMO_USE_DYNAMIC": "True",
        "ACCELERATE_DYNAMO_USE_REGIONAL_COMPILATION": "True",
        "ACCELERATE_DEBUG_MODE": "true",
        "ACCELERATE_CPU_AFFINITY": "1",
        "KMP_AFFINITY": "granularity=fine,compact,1,0",
        "KMP_BLOCKTIME": "1",
        "OMP_NUM_THREADS": "3",
        # More than one process: the address of the main process is given, the port as passed.
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": "4321",
    }
    assert [record for record in caplog.records if DEFAULTS_NOTICE in record.getMessage()] == []


def test_config_file_gives_defaults_and_the_command_line_wins(report_script, tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(
        "compute_environment: LOCAL_MACHINE\n"
        "debug: true\n"
        "distributed_type: 'NO'\n"
        "mixed_precision: fp16\n"
        "num_processes: 1\n"
        "num_machines: 1\n"
        "use_cpu: true\n",
        encoding="utf-8",
    )
    parser = launch_command_parser()

    first = tmp_path / "first.json"
    args = parser.parse_args(["--config_file", str(config), str(report_script), str(first)])
    launch_command(args)
    assert args.mixed_precision == "fp16"
    assert args.num_processes == 1
    assert args.num_machines == 1
    assert args.debug is True
    assert args.use_cpu is True
    assert args.gpu_ids == "all"
    assert args.dynamo_backend == "no"
    env = read_report(first)["env"]
    assert env["ACCELERATE_MIXED_PRECISION"] == "fp16"
    assert env["ACCELERATE_USE_CPU"] == "True"
    assert env["ACCELERATE_DEBUG_MODE"] == "true"
    assert env["ACCELERATE_DYNAMO_BACKEND"] == "NO"
    assert "MASTER_ADDR" not in env

    # The same file again, with values on the command line.
    second = tmp_path / "second.json"
    args = parser.parse_args(
        [
            "--config_file",
            str(config),
            "--mixed_precision",
            "no",
            "--num_processes",
            "3",
            "--gpu_ids",
            "0,1",
            str(report_script),
            str(second),
        ]
    )
    launch_command(args)
    assert args.mixed_precision == "no"
    assert args.num_processes == 3
    assert args.gpu_ids == "0,1"
    env = read_report(second)["env"]
    assert env["ACCELERATE_MIXED_PRECISION"] == "no"
    assert env["MASTER_ADDR"] == "127.0.0.1"
    assert env["MASTER_PORT"] == "29500"


def test_config_file_without_a_process_count_is_refused(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(
        "compute_environment: LOCAL_MACHINE\ndistributed_type: 'NO'\nnum_processes: -1\nuse_cpu: true\n",
        encoding="utf-8",
    )
    parser = launch_command_parser()
    args = parser.parse_args(["--config_file", str(config), "train.py"])
    with pytest.raises(ValueError) as exc_info:
        launch_command(args)
    assert str(exc_info.value) == "You need to manually pass in `--num_processes` using this config yaml."


def test_config_file_with_one_gpu_id_for_multi_gpu_is_refused(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(
        "compute_environment: LOCAL_MACHINE\n"
        "distributed_type: MULTI_GPU\n"
        "gpu_ids: '0'\n"
        "num_processes: 2\n"
        "num_machines: 1\n"
        "use_cpu: false\n",
        encoding="utf-8",
    )
    args = launch_command_parser().parse_args(["--config_file", str(config), "train.py"])
    with pytest.raises(ValueError) as exc_info:
        launch_command(args)
    assert str(exc_info.value) == (
        "Less than two GPU ids were configured and tried to run on multiple GPUs. "
        "Please ensure at least two are specified for `--gpu_ids`, or use `--gpu_ids='all'`."
    )
    assert args.multi_gpu is True


def test_simple_launcher_runs_the_script_with_its_arguments(report_script, tmp_path):
    out = tmp_path / "out.json"
    args = launch_command_parser().parse_args([*EXPLICIT, str(report_script), str(out), "a b", "--flag"])
    assert simple_launcher(args) is None
    report = read_report(out)
    assert report["argv"] == [str(out), "a b", "--flag"]
    assert report["env"]["ACCELERATE_USE_CPU"] == "True"
    assert report["env"]["ACCELERATE_MIXED_PRECISION"] == "no"
    assert report["env"]["OMP_NUM_THREADS"] == "1"


def test_simple_launcher_runs_a_module(report_script, tmp_path, monkeypatch):
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "reporter.py").write_text(REPORT_SCRIPT, encoding="utf-8")
    monkeypatch.chdir(package)
    out = tmp_path / "module.json"
    args = launch_command_parser().parse_args([*EXPLICIT, "--module", "reporter", str(out), "x"])
    simple_launcher(args)
    assert read_report(out)["argv"] == [str(out), "x"]


def test_simple_launcher_runs_a_program_directly_with_no_python(report_script, tmp_path):
    out = tmp_path / "direct.json"
    # The program is the interpreter itself: it would not run as a script of another interpreter.
    args = launch_command_parser().parse_args(
        [*EXPLICIT, "--no_python", sys.executable, str(report_script), str(out), "y"]
    )
    simple_launcher(args)
    assert read_report(out)["argv"] == [str(out), "y"]


def test_failing_script_raises_with_its_status_and_stderr(tmp_path, capfd):
    script = tmp_path / "fail.py"
    script.write_text("import sys\nprint('first line', file=sys.stderr)\nsys.exit('the real cause')\n", encoding="utf-8")
    args = launch_command_parser().parse_args([*EXPLICIT, str(script), "arg"])
    with pytest.raises(Exception) as exc_info:
        simple_launcher(args)
    error = exc_info.value
    assert exc_info.type.__name__ == "CalledProcessError"
    assert error.returncode == 1
    assert error.cmd == [sys.executable, str(script), "arg"]
    assert "first line" in error.stderr
    assert "the real cause" in error.stderr
    assert isinstance(error.__cause__, RuntimeError)
    assert "the real cause" in str(error.__cause__)
    # What the script wrote still reaches the launcher's own stderr.
    captured = capfd.readouterr().err
    assert "first line" in captured
    assert "the real cause" in captured


def test_exit_status_of_the_script_is_reported(tmp_path, capfd):
    script = tmp_path / "status.py"
    script.write_text("import sys\nsys.exit(7)\n", encoding="utf-8")
    parser = launch_command_parser()
    with pytest.raises(Exception) as exc_info:
        simple_launcher(parser.parse_args([*EXPLICIT, str(script)]))
    assert exc_info.type.__name__ == "CalledProcessError"
    assert exc_info.value.returncode == 7
    assert exc_info.value.stderr == ""

    # The same failure, launched quietly, ends the launcher with status 1 and no launcher error.
    with pytest.raises(SystemExit) as quiet_info:
        simple_launcher(parser.parse_args([*EXPLICIT, "--quiet", str(script)]))
    assert quiet_info.value.code == 1

    # A script that succeeds after one that failed is launched as usual.
    ok = tmp_path / "ok.py"
    ok.write_text("", encoding="utf-8")
    assert simple_launcher(parser.parse_args([*EXPLICIT, "--quiet", str(ok)])) is None


def test_stderr_kept_for_the_error_is_bounded_to_its_tail(tmp_path, capfd):
    script = tmp_path / "flood.py"
    limit = CHILD_STDERR_CHUNK_SIZE * CHILD_STDERR_TAIL_CHUNKS
    script.write_text(
        "import sys\n"
        "sys.stderr.write('HEAD-MARKER\\n')\n"
        f"for _ in range({limit // 50 + 2000}):\n"
        "    sys.stderr.write('y' * 49 + '\\n')\n"
        "sys.stderr.write('TAIL-MARKER\\n')\n"
        "sys.exit(3)\n",
        encoding="utf-8",
    )
    args = launch_command_parser().parse_args([*EXPLICIT, str(script)])
    with pytest.raises(Exception) as exc_info:
        simple_launcher(args)
    assert exc_info.value.returncode == 3
    kept = exc_info.value.stderr
    assert len(kept) <= limit
    assert "TAIL-MARKER" in kept
    assert "HEAD-MARKER" not in kept
    # Everything was written through, the beginning included.
    captured = capfd.readouterr().err
    assert len(captured) > limit
    assert "HEAD-MARKER" in captured
    assert "TAIL-MARKER" in captured


def test_module_and_no_python_together_are_refused(tmp_path):
    parser = launch_command_parser()
    args = parser.parse_args([*EXPLICIT, "--module", "--no_python", "train"])
    with pytest.raises(ValueError) as exc_info:
        simple_launcher(args)
    assert str(exc_info.value) == "--module and --no_python cannot be used together"

    multi = parser.parse_args(
        [
            "--multi_gpu",
            "--num_processes",
            "2",
            "--num_machines",
            "1",
            "--mixed_precision",
            "no",
            "--dynamo_backend",
            "no",
            "--main_process_port",
            "0",
            "--module",
            "--no_python",
            "train",
        ]
    )
    with pytest.raises(ValueError) as exc_info:
        multi_gpu_launcher(multi)
    assert str(exc_info.value) == "--module and --no_python cannot be used together"


def test_multi_gpu_launcher_starts_one_worker_per_process(report_script, tmp_path):
    out = tmp_path / "worker"
    args = launch_command_parser().parse_args(
        [
            "--multi_gpu",
            "--num_processes",
            "2",
            "--num_machines",
            "1",
            "--mixed_precision",
            "fp16",
            "--dynamo_backend",
            "no",
            "--main_process_port",
            "0",
            str(report_script),
            str(out),
            "--epochs",
            "1",
        ]
    )
    assert multi_gpu_launcher(args) is None
    written = sorted(path.name for path in tmp_path.glob("worker*"))
    assert written == ["worker0", "worker1"]
    for rank in ["0", "1"]:
        report = read_report(tmp_path / ("worker" + rank))
        assert report["argv"] == [str(out), "--epochs", "1"]
        assert report["env"]["RANK"] == rank
        assert report["env"]["WORLD_SIZE"] == "2"
        assert report["env"]["ACCELERATE_MIXED_PRECISION"] == "fp16"
        assert report["env"]["ACCELERATE_DYNAMO_BACKEND"] == "NO"
        assert "ACCELERATE_USE_CPU" not in report["env"]
    # The environment prepared for the workers does not stay in the launcher's own.
    assert "ACCELERATE_MIXED_PRECISION" not in os.environ


def test_launch_command_sends_multi_gpu_to_the_distributed_launcher(report_script, tmp_path):
    out = tmp_path / "worker"
    args = launch_command_parser().parse_args(
        [
            "--multi_gpu",
            "--num_processes",
            "2",
            "--num_machines",
            "1",
            "--mixed_precision",
            "no",
            "--dynamo_backend",
            "no",
            "--main_process_port",
            "0",
            "--config_file",
            str(tmp_path / "config.yaml"),
            str(report_script),
            str(out),
        ]
    )
    (tmp_path / "config.yaml").write_text(
        "compute_environment: LOCAL_MACHINE\ndistributed_type: MULTI_GPU\nnum_processes: 4\nuse_cpu: false\n",
        encoding="utf-8",
    )
    launch_command(args)
    # The count of the command line, not the file's four.
    assert sorted(path.name for path in tmp_path.glob("worker*")) == ["worker0", "worker1"]
    assert read_report(tmp_path / "worker1")["env"]["WORLD_SIZE"] == "2"
