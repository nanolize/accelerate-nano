"""The argument parser of `accelerate launch`, through `launch_command_parser`."""

import argparse
import sys

import pytest

from accelerate.commands.launch import launch_command, launch_command_parser


def test_defaults_of_a_bare_script():
    args = launch_command_parser().parse_args(["train.py"])
    assert args.training_script == "train.py"
    assert args.training_script_args == []
    assert args.config_file is None
    assert args.cpu is False
    assert args.multi_gpu is False
    assert args.tpu is False
    assert args.use_deepspeed is False
    assert args.use_fsdp is False
    assert args.use_megatron_lm is False
    assert args.use_parallelism_config is False
    assert args.mixed_precision is None
    assert args.num_processes is None
    assert args.num_machines is None
    assert args.num_cpu_threads_per_process is None
    assert args.dynamo_backend is None
    assert args.dynamo_mode == "default"
    assert args.dynamo_use_fullgraph is False
    assert args.dynamo_use_dynamic is None
    assert args.gpu_ids is None
    assert args.main_process_ip is None
    assert args.main_process_port is None
    assert args.tee == "0"
    assert args.role == "default"
    assert args.rdzv_backend == "static"
    assert args.rdzv_conf == ""
    assert args.max_restarts == 0
    assert args.monitor_interval == 0.1
    assert args.fsdp_version == "1"
    assert args.fsdp_min_num_params == 100000000
    assert args.fsdp_sharding_strategy == "FULL_SHARD"
    assert args.fsdp_sync_module_states == "true"
    assert args.megatron_lm_tp_degree == 1
    assert args.megatron_lm_gradient_clipping == 1.0
    assert args.fp8_backend is None
    assert args.fp8_format == "HYBRID"
    assert args.fp8_amax_history_len == 1024
    assert args.fp8_override_linear_precision == (False, False, False)
    assert args.mpirun_hostfile is None
    assert args.parallelism_config_cp_backend == "torch"
    assert args.parallelism_config_sp_attn_implementation == "sdpa"
    assert not args.debug
    assert not args.quiet
    assert not args.module
    assert not args.no_python
    assert not hasattr(args, "func")


def test_everything_after_the_script_belongs_to_the_script():
    args = launch_command_parser().parse_args(
        ["--num_processes", "2", "train.py", "--cpu", "--lr", "0.1", "--num_processes", "8", "data"]
    )
    assert args.training_script == "train.py"
    assert args.training_script_args == ["--cpu", "--lr", "0.1", "--num_processes", "8", "data"]
    # Options after the script are not the launcher's.
    assert args.cpu is False
    assert args.num_processes == 2


def test_values_are_converted():
    args = launch_command_parser().parse_args(
        [
            "--num_processes",
            "4",
            "--num_machines",
            "2",
            "--machine_rank",
            "1",
            "--main_process_port",
            "8080",
            "--monitor_interval",
            "2.5",
            "--gradient_clipping",
            "0.5",
            "--max_restarts",
            "3",
            "--fp8_override_linear_precision",
            "true,false,true",
            "--fp8_pad_inner_dim",
            "false",
            "--mixed_precision",
            "fp16",
            "--dynamo_backend",
            "inductor",
            "--gpu_ids",
            "0,1",
            "train.py",
        ]
    )
    assert args.num_processes == 4
    assert args.num_machines == 2
    assert args.machine_rank == 1
    assert args.main_process_port == 8080
    assert args.monitor_interval == 2.5
    assert args.gradient_clipping == 0.5
    assert args.max_restarts == 3
    assert args.fp8_override_linear_precision == (True, False, True)
    assert not args.fp8_pad_inner_dim
    assert args.mixed_precision == "fp16"
    assert args.dynamo_backend == "inductor"
    # The ids stay the comma-separated text they were given as.
    assert args.gpu_ids == "0,1"


def test_flags_and_short_options():
    args = launch_command_parser().parse_args(
        ["--cpu", "-q", "-m", "--debug", "--dynamo_use_dynamic", "--enable_cpu_affinity", "-t", "3", "pkg.train"]
    )
    assert args.cpu is True
    assert args.quiet is True
    assert args.module is True
    assert args.debug is True
    assert args.dynamo_use_dynamic is True
    assert args.enable_cpu_affinity is True
    assert args.tee == "3"
    assert args.training_script == "pkg.train"


@pytest.mark.parametrize(
    "hyphen, underscore, name, value",
    [
        (["--config-file", "c.yaml"], ["--config_file", "c.yaml"], "config_file", "c.yaml"),
        (["--num-cpu-threads-per-process", "3"], ["--num_cpu_threads_per_process", "3"], "num_cpu_threads_per_process", 3),
        (["--use-megatron-lm"], ["--use_megatron_lm"], "use_megatron_lm", True),
        (["--fsdp-min-num-params", "7"], ["--fsdp_min_num_params", "7"], "fsdp_min_num_params", 7),
        (["--main-process-ip", "10.0.0.1"], ["--main_process_ip", "10.0.0.1"], "main_process_ip", "10.0.0.1"),
        (["--no-python"], ["--no_python"], "no_python", True),
        (["--fp8-backend", "te"], ["--fp8_backend", "te"], "fp8_backend", "te"),
    ],
)
def test_hyphens_and_underscores_name_the_same_option(hyphen, underscore, name, value):
    parser = launch_command_parser()
    with_hyphen = parser.parse_args([*hyphen, "train.py"])
    with_underscore = parser.parse_args([*underscore, "train.py"])
    assert getattr(with_hyphen, name) == value
    assert getattr(with_underscore, name) == value
    assert with_hyphen.training_script == "train.py"
    assert with_underscore.training_script == "train.py"


def test_tpu_cluster_flags_share_one_destination():
    parser = launch_command_parser()
    assert parser.parse_args(["train.py"]).tpu_use_cluster is False
    assert parser.parse_args(["--tpu_cluster", "train.py"]).tpu_use_cluster is True
    assert parser.parse_args(["--tpu_cluster", "--no_tpu_cluster", "train.py"]).tpu_use_cluster is False
    assert not hasattr(parser.parse_args(["--tpu_cluster", "train.py"]), "tpu_cluster")


def test_repeated_vm_and_env_are_collected():
    parser = launch_command_parser()
    args = parser.parse_args(["--vm", "a", "--vm", "b", "--env", "X=1", "train.py"])
    assert args.vm == ["a", "b"]
    assert args.env == ["X=1"]
    bare = parser.parse_args(["train.py"])
    assert bare.vm is None
    assert bare.env is None


@pytest.mark.parametrize(
    "argv",
    [
        [],  # no training script
        ["--mixed_precision", "fp4", "train.py"],
        ["--dynamo_backend", "INDUCTOR", "train.py"],  # choices are lower case
        ["--dynamo_mode", "fastest", "train.py"],
        ["--fsdp_version", "3", "train.py"],
        ["--fp8_backend", "msamp", "train.py"],
        ["--fp8_format", "e4m3", "train.py"],
        ["--num_processes", "two", "train.py"],
        ["--monitor_interval", "fast", "train.py"],
        ["--num_proc", "2", "train.py"],  # abbreviations are not accepted
    ],
)
def test_rejected_command_lines_exit_with_status_2(argv, capsys):
    parser = launch_command_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(argv)
    assert exc_info.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error:" in captured.err


def test_each_accepted_choice_is_kept_as_given():
    parser = launch_command_parser()
    for precision in ["no", "fp16", "bf16", "fp8"]:
        assert parser.parse_args(["--mixed_precision", precision, "train.py"]).mixed_precision == precision
    for version in ["1", "2"]:
        assert parser.parse_args(["--fsdp_version", version, "train.py"]).fsdp_version == version
    for fp8_format in ["HYBRID", "E4M3", "E5M2"]:
        assert parser.parse_args(["--fp8_format", fp8_format, "train.py"]).fp8_format == fp8_format
    for algo in ["max", "most_recent"]:
        assert parser.parse_args(["--fp8_amax_compute_algo", algo, "train.py"]).fp8_amax_compute_algo == algo


def test_registered_under_a_subparser_as_launch():
    root = argparse.ArgumentParser("accelerate")
    subparsers = root.add_subparsers()
    parser = launch_command_parser(subparsers=subparsers)
    args = root.parse_args(["launch", "--cpu", "--num_processes", "3", "train.py", "--epochs", "1"])
    assert args.func == launch_command
    assert args.cpu is True
    assert args.num_processes == 3
    assert args.training_script == "train.py"
    assert args.training_script_args == ["--epochs", "1"]
    # What is returned is the parser of the sub-command itself.
    direct = parser.parse_args(["train.py"])
    assert direct.func == launch_command
    assert direct.training_script == "train.py"
    with pytest.raises(SystemExit) as exc_info:
        root.parse_args(["start", "train.py"])
    assert exc_info.value.code == 2


def help_for(command_line, monkeypatch):
    # The help is laid out for the command line it was asked on: fix that line and the width.
    monkeypatch.setenv("COLUMNS", "400")
    previous = sys.argv
    sys.argv = command_line
    try:
        return launch_command_parser().format_help()
    finally:
        sys.argv = previous


def test_help_of_a_bare_command_lists_every_group(monkeypatch):
    text = help_for(["accelerate", "launch"], monkeypatch)
    for title in [
        "Hardware Selection Arguments",
        "Resource Selection Arguments",
        "Training Paradigm Arguments",
        "Distributed GPUs",
        "TPU",
        "DeepSpeed Arguments",
        "FSDP Arguments",
        "Megatron-LM Arguments",
        "FP8 Arguments",
        "AWS Arguments",
        "MPI Arguments",
        "ParallelismConfig Arguments",
    ]:
        assert title + ":" in text
    for option in ["--cpu", "--multi_gpu", "--tpu", "--use_deepspeed", "--use_fsdp", "--zero_stage", "--fsdp_version"]:
        assert option in text
    assert "(currently selected)" not in text
    assert "Launch a python script in a distributed scenario." in text
    # Only the underscore spelling of an option is listed.
    for hidden in ["--multi-gpu", "--config-file", "--use-fsdp", "--main-process-port"]:
        assert hidden not in text
    # The description names the hyphen spelling once, as an example.
    assert text.count("--num-processes") == 1


def test_help_shows_only_the_groups_of_what_was_selected(monkeypatch):
    text = help_for(["accelerate", "launch", "--multi_gpu", "--use_fsdp", "-h"], monkeypatch)
    assert "Distributed GPUs:" in text
    assert "--gpu_ids" in text
    assert "FSDP Arguments:" in text
    assert "--fsdp_version" in text
    # What was not selected is left out.
    assert "--cpu" not in text
    assert "--use_deepspeed" not in text
    assert "DeepSpeed Arguments:" not in text
    assert "--zero_stage" not in text
    assert "Megatron-LM Arguments:" not in text
    assert "AWS Arguments:" not in text
    assert "TPU:" not in text
    assert "--tpu_use_sudo" not in text
    # The resource options stay.
    assert "Resource Selection Arguments:" in text
    assert "--mixed_precision" in text


def test_help_accepts_the_hyphen_spelling_of_a_selection(monkeypatch):
    text = help_for(["accelerate", "launch", "--use-deepspeed", "-h"], monkeypatch)
    assert "DeepSpeed Arguments:" in text
    assert "--zero_stage" in text
    assert "FSDP Arguments:" not in text
    assert "--fsdp_version" not in text
    assert "Distributed GPUs:" not in text
    assert "--multi_gpu" not in text
