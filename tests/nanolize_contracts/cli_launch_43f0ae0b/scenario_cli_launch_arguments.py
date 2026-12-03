"""Inputs of `accelerate launch`: what the parser makes of a command line, and what a launch refuses."""

import os

from accelerate.commands.launch import launch_command, launch_command_parser


def parsed(argv):
    values = dict(vars(launch_command_parser().parse_args(argv)))
    if "nondefault" in values:
        values["nondefault"] = sorted(values["nondefault"])
    return sorted(values.items())


def launched(argv, tmp_path, config=None):
    script = tmp_path / "train.py"
    script.write_text("", encoding="utf-8")
    if config is not None:
        config_file = tmp_path / "config.yaml"
        config_file.write_text(config, encoding="utf-8")
        argv = ["--config_file", str(config_file), *argv]
    args = launch_command_parser().parse_args([*argv, str(script)])
    previous = os.environ.get("OMP_NUM_THREADS")
    os.environ["OMP_NUM_THREADS"] = "1"
    try:
        launch_command(args)
    finally:
        if previous is None:
            os.environ.pop("OMP_NUM_THREADS", None)
        else:
            os.environ["OMP_NUM_THREADS"] = previous
    values = dict(vars(args))
    # The paths of this run are no part of the case.
    for name in ["training_script", "config_file"]:
        values.pop(name, None)
    values["nondefault"] = sorted(values.get("nondefault", []))
    return sorted(values.items())


def scenario_parse_bare_script():
    return parsed(["train.py"])


def scenario_parse_script_with_trailing_arguments():
    return parsed(["--cpu", "train.py", "--cpu", "-q", "--lr", "1e-3"])


def scenario_parse_hyphen_options_of_each_group():
    return parsed(
        [
            "--multi-gpu",
            "--num-processes",
            "4",
            "--mixed-precision",
            "bf16",
            "--main-process-port",
            "0",
            "--fsdp-version",
            "2",
            "--zero-stage",
            "3",
            "--megatron-lm-tp-degree",
            "2",
            "--fp8-override-linear-precision",
            "true,false,yes",
            "--parallelism-config-tp-size",
            "2",
            "--mpirun-hostfile",
            "hosts",
            "train.py",
        ]
    )


def scenario_parse_tpu_cluster_options():
    return parsed(["--tpu", "--tpu_cluster", "--tpu_use_sudo", "--vm", "a", "--vm", "b", "--env", "K=V", "train.py"])


def scenario_parse_megatron_bool_option_given_false_text():
    return parsed(["--megatron_lm_use_custom_fsdp", "False", "--megatron_lm_no_load_optim", "", "train.py"])


def scenario_launch_cpu_and_multi_gpu_together():
    launch_command(launch_command_parser().parse_args(["--cpu", "--multi_gpu", "train.py"]))


def scenario_launch_multi_gpu_with_one_process():
    launch_command(launch_command_parser().parse_args(["--multi_gpu", "--num_processes", "1", "train.py"]))


def scenario_launch_parallelism_config_without_fsdp():
    launch_command(launch_command_parser().parse_args(["--cpu", "--use_parallelism_config", "train.py"]))


def scenario_launch_cpu_with_nothing_else(tmp_path):
    return launched(["--cpu"], tmp_path)


def scenario_launch_cpu_with_every_default_passed(tmp_path):
    return launched(
        [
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
            "2",
        ],
        tmp_path,
    )


def scenario_launch_cpu_machine_config_file(tmp_path):
    return launched(
        [],
        tmp_path,
        config=(
            "compute_environment: LOCAL_MACHINE\n"
            "debug: true\n"
            "distributed_type: 'NO'\n"
            "mixed_precision: fp16\n"
            "num_processes: 1\n"
            "num_machines: 1\n"
            "use_cpu: true\n"
            "fsdp_config:\n"
            "  fsdp_sync_module_states: false\n"
            "dynamo_config:\n"
            "  dynamo_backend: EAGER\n"
            "  use_fullgraph: true\n"
        ),
    )


def scenario_launch_config_file_overridden_on_command_line(tmp_path):
    return launched(
        ["--mixed_precision", "no", "--num_processes", "2", "--fsdp_sync_module_states", "true"],
        tmp_path,
        config=(
            "compute_environment: LOCAL_MACHINE\n"
            "distributed_type: 'NO'\n"
            "mixed_precision: fp16\n"
            "num_processes: 1\n"
            "num_machines: 1\n"
            "use_cpu: true\n"
            "fsdp_config:\n"
            "  fsdp_sync_module_states: false\n"
        ),
    )


def scenario_launch_config_file_num_processes_minus_one(tmp_path):
    return launched(
        [],
        tmp_path,
        config="compute_environment: LOCAL_MACHINE\ndistributed_type: 'NO'\nnum_processes: -1\nuse_cpu: true\n",
    )


def scenario_launch_config_file_of_unknown_keys(tmp_path):
    try:
        return launched(
            [],
            tmp_path,
            config="compute_environment: LOCAL_MACHINE\ndistributed_type: 'NO'\nnum_processes: 1\nuse_cpu: true\nnot_a_key: 1\n",
        )
    except ValueError as error:
        # The message names the file of this run: keep what follows it.
        return [type(error).__name__, str(error).split("config.yaml")[-1]]
