import argparse
import os
import subprocess
import sys
import warnings
from ast import literal_eval
from shutil import which
from typing import Any

import torch

from ..commands.config.config_args import SageMakerConfig
from ..utils import (
    DynamoBackend,
    PrecisionType,
    get_torch_accelerator_backend,
    is_fp8_available,
    is_torch_xla_available,
)
from ..utils.constants import DEEPSPEED_MULTINODE_LAUNCHERS, DEVICE_VISIBLE_DEVICES_ENV_VARS
from ..utils.other import get_free_port, is_port_in_use, merge_dicts
from ..utils.versions import compare_versions
from . import str_to_bool
from .dataclasses import DistributedType, SageMakerDistributedType


_MODULE_AND_NO_PYTHON = "--module and --no_python cannot be used together"


def _filter_args(args, parser, default_args=[]):
    """The defaults of `parser` for `default_args`, with the values `args` has for the same names."""
    new_args, _ = parser.parse_known_args(default_args)
    for key, value in vars(args).items():
        if key in vars(new_args):
            setattr(new_args, key, value)
    return new_args


def _get_mpirun_args():
    """The MPI program and its options for: host file, process count, processes per node, binding ("" if none)."""
    mpi_app = next((app for app in ("mpirun", "mpiexec") if which(app)), None)
    if mpi_app is None:
        raise OSError("mpirun or mpiexec were not found. Ensure that Intel MPI, Open MPI, or MVAPICH are installed.")
    if b"Open MPI" in subprocess.check_output([mpi_app, "--version"]):
        return mpi_app, "--hostfile", "-n", "--npernode", "--bind-to"
    # Intel MPI and MVAPICH
    return mpi_app, "-f", "-n", "-ppn", ""


def setup_fp8_env(args: argparse.Namespace, current_env: dict[str, str]):
    for name, value in vars(args).items():
        if not name.startswith("fp8_") or value is None:
            continue
        if name == "fp8_override_linear_precision":
            for i, key in enumerate(("FPROP", "DGRAD", "WGRAD")):
                current_env[f"ACCELERATE_FP8_OVERRIDE_{key}"] = str(value[i])
        else:
            current_env[f"ACCELERATE_{name.upper()}"] = str(value)
    return current_env


def _export(env, args, env_prefix, arg_prefix, names, optional=False, lower=False):
    """Sets `env[env_prefix + NAME]` to the text of `args.<arg_prefix><name>`, leaving out None when `optional`."""
    for name in names:
        value = getattr(args, arg_prefix + name)
        if optional and value is None:
            continue
        env[env_prefix + name.upper()] = str(value).lower() if lower else str(value)


def _launch_env(args, gpu_ids):
    env = os.environ.copy()
    if args.debug:
        env["ACCELERATE_DEBUG_MODE"] = "true"
    if gpu_ids != "all" and args.gpu_ids is not None:
        device_type, _ = get_torch_accelerator_backend(check_available=False)
        visible_devices = DEVICE_VISIBLE_DEVICES_ENV_VARS.get(device_type)
        if visible_devices is not None:
            env[visible_devices] = gpu_ids
    return env


def _mixed_precision(args):
    try:
        return str(PrecisionType(args.mixed_precision.lower()))
    except ValueError:
        raise ValueError(
            f"Unknown mixed_precision mode: {args.mixed_precision.lower()}. Choose between {PrecisionType.list()}."
        )


def _dynamo_backend(args):
    try:
        return DynamoBackend(args.dynamo_backend.upper()).value
    except ValueError:
        raise ValueError(
            f"Unknown dynamo backend: {args.dynamo_backend.upper()}. Choose between {DynamoBackend.list()}."
        )


def _set_mixed_precision_env(args, env):
    env["ACCELERATE_MIXED_PRECISION"] = _mixed_precision(args)
    if args.mixed_precision.lower() == "fp8":
        if not is_fp8_available():
            raise RuntimeError(
                "FP8 is not available on this machine. Please ensure that either Transformer Engine or torchao is installed."
            )
        setup_fp8_env(args, env)


def _set_dynamo_env(args, env):
    env["ACCELERATE_DYNAMO_BACKEND"] = _dynamo_backend(args)
    env["ACCELERATE_DYNAMO_MODE"] = args.dynamo_mode
    env["ACCELERATE_DYNAMO_USE_FULLGRAPH"] = str(args.dynamo_use_fullgraph)
    if args.dynamo_use_dynamic is not None:
        env["ACCELERATE_DYNAMO_USE_DYNAMIC"] = str(args.dynamo_use_dynamic)
    env["ACCELERATE_DYNAMO_USE_REGIONAL_COMPILATION"] = str(args.dynamo_use_regional_compilation)


def prepare_simple_launcher_cmd_env(args: argparse.Namespace) -> tuple[list[str], dict[str, str]]:
    if args.no_python and args.module:
        raise ValueError(_MODULE_AND_NO_PYTHON)
    num_processes = getattr(args, "num_processes", None)
    num_machines = args.num_machines

    cmd = []
    if args.mpirun_hostfile is not None:
        mpi_app, hostfile_arg, num_proc_arg, proc_per_node_arg, bind_to_arg = _get_mpirun_args()
        per_node = str(num_processes // num_machines) if num_processes and num_machines else "1"
        cmd += [mpi_app, hostfile_arg, args.mpirun_hostfile, proc_per_node_arg, per_node]
        if num_processes:
            cmd += [num_proc_arg, str(num_processes)]
        if bind_to_arg:
            cmd += [bind_to_arg, getattr(args, "bind-to", "socket")]
    if not args.no_python:
        cmd.append(sys.executable)
        if args.module:
            cmd.append("-m")
    cmd.append(args.training_script)
    cmd.extend(args.training_script_args)

    current_env = _launch_env(args, args.gpu_ids)
    current_env["ACCELERATE_USE_CPU"] = str(args.cpu or args.use_cpu)
    if num_machines > 1:
        assert args.main_process_ip is not None, (
            "When using multiple machines, you need to specify the main process IP."
        )
        assert args.main_process_port is not None, (
            "When using multiple machines, you need to specify the main process port."
        )
    if (num_processes is not None and num_processes > 1) or num_machines > 1:
        current_env["MASTER_ADDR"] = args.main_process_ip if args.main_process_ip is not None else "127.0.0.1"
        current_env["MASTER_PORT"] = str(args.main_process_port) if args.main_process_port is not None else "29500"
    if str_to_bool(current_env["ACCELERATE_USE_CPU"]):
        current_env["KMP_AFFINITY"] = "granularity=fine,compact,1,0"
        current_env["KMP_BLOCKTIME"] = str(1)

    _set_mixed_precision_env(args, current_env)
    _set_dynamo_env(args, current_env)
    current_env["OMP_NUM_THREADS"] = str(args.num_cpu_threads_per_process)
    if args.enable_cpu_affinity:
        current_env["ACCELERATE_CPU_AFFINITY"] = "1"
    return cmd, current_env


def _resolve_main_process_port(args):
    if args.main_process_port == 0:
        args.main_process_port = get_free_port()
    elif args.main_process_port is None:
        args.main_process_port = 29500


def _set_torchrun_args(args):
    """Sets on `args` the options of torchrun for the processes of this machine."""
    port = args.main_process_port
    if args.num_machines > 1:
        args.nproc_per_node = str(args.num_processes // args.num_machines)
        args.nnodes = str(args.num_machines)
        args.node_rank = int(args.machine_rank)
        if getattr(args, "same_network", False):
            args.master_addr = str(args.main_process_ip)
            args.master_port = str(port)
        else:
            args.rdzv_endpoint = f"{args.main_process_ip}:{port}"
    else:
        args.nproc_per_node = str(args.num_processes)
        if port is not None:
            args.master_port = str(port)


def _check_port_and_module_flags(args):
    port = args.main_process_port
    # Several launchers may run on one machine (to split the logs, for instance): only the main one checks.
    if (args.num_machines <= 1 or int(args.machine_rank) == 0) and is_port_in_use(port):
        if args.num_machines > 1:
            raise ConnectionError(
                f"Tried to launch distributed communication on port `{port}`, but another process is utilizing it. "
                "Please specify a different port (such as using the `--main_process_port` flag or specifying a different `main_process_port` in your config file)"
                " and rerun your script. To automatically use the next open port (on a single node), you can set this to `0`."
            )
        args.standalone = True
        warnings.warn(
            f"Port `{port}` is already in use. "
            "Accelerate will attempt to launch in a standalone-like mode by finding an open port automatically for this session. "
            "If this current attempt fails, or for more control in future runs, please specify a different port "
            "(e.g., `--main_process_port <your_chosen_port>`) or use `--main_process_port 0` for automatic selection "
            "in your launch command or Accelerate config file."
        )

    if args.module and args.no_python:
        raise ValueError(_MODULE_AND_NO_PYTHON)
    elif args.module:
        args.module = True
    elif args.no_python:
        args.no_python = True


def prepare_multi_gpu_env(args: argparse.Namespace) -> dict[str, str]:
    """Also sets the torchrun options on `args`; a `main_process_port` of 0 is replaced by a free port."""
    _resolve_main_process_port(args)
    _set_torchrun_args(args)
    _check_port_and_module_flags(args)

    current_env = _launch_env(args, getattr(args, "gpu_ids", "all"))
    _set_mixed_precision_env(args, current_env)
    _set_dynamo_env(args, current_env)

    if args.use_fsdp:
        current_env["ACCELERATE_USE_FSDP"] = "true"
        if args.fsdp_cpu_ram_efficient_loading and not args.fsdp_sync_module_states:
            raise ValueError("When using `--fsdp_cpu_ram_efficient_loading` set `--fsdp_sync_module_states` to `True`")
        current_env["FSDP_VERSION"] = str(args.fsdp_version) if hasattr(args, "fsdp_version") else "1"
        _export(current_env, args, "FSDP_", "fsdp_", ["sharding_strategy", "min_num_params"])
        _export(
            current_env,
            args,
            "FSDP_",
            "fsdp_",
            [
                "reshard_after_forward",
                "offload_params",
                "forward_prefetch",
                "use_orig_params",
                "cpu_ram_efficient_loading",
                "sync_module_states",
                "activation_checkpointing",
                "activation_checkpointing_offload",
            ],
            lower=True,
        )
        _export(
            current_env,
            args,
            "FSDP_",
            "fsdp_",
            ["auto_wrap_policy", "backward_prefetch", "state_dict_type"],
            optional=True,
        )
        if args.fsdp_transformer_layer_cls_to_wrap is not None:
            current_env["FSDP_TRANSFORMER_CLS_TO_WRAP"] = str(args.fsdp_transformer_layer_cls_to_wrap)
        if getattr(args, "fsdp_ignored_modules", None) is not None:
            current_env["FSDP_IGNORED_MODULES"] = str(args.fsdp_ignored_modules)

    if args.use_megatron_lm:
        current_env["ACCELERATE_USE_MEGATRON_LM"] = "true"
        _export(
            current_env,
            args,
            "MEGATRON_LM_",
            "megatron_lm_",
            ["tp_degree", "use_custom_fsdp", "pp_degree", "gradient_clipping"],
        )
        _export(
            current_env,
            args,
            "MEGATRON_LM_",
            "megatron_lm_",
            [
                "no_load_optim",
                "eod_mask_loss",
                "no_save_optim",
                "optimizer_cpu_offload",
                "use_precision_aware_optimizer",
                "overlap_cpu_optimizer_d2h_h2d",
                "decoder_last_pipeline_num_layers",
                "num_micro_batches",
                "sequence_parallelism",
                "recompute_activations",
                "use_distributed_optimizer",
                "recompute_granularity",
                "recompute_method",
                "recompute_num_layers",
                "attention_backend",
                "expert_model_parallel_size",
                "context_parallel_size",
                "attention_dropout",
                "hidden_dropout",
                "attention_softmax_in_fp32",
                "expert_tensor_parallel_size",
                "calculate_per_token_loss",
                "use_rotary_position_embeddings",
            ],
            optional=True,
        )

    current_env["OMP_NUM_THREADS"] = str(args.num_cpu_threads_per_process)
    if args.enable_cpu_affinity:
        current_env["ACCELERATE_CPU_AFFINITY"] = "1"
    if args.use_parallelism_config:
        current_env = prepare_extend_env_parallelism_config(args, current_env)
    return current_env


def prepare_extend_env_parallelism_config(
    args: argparse.Namespace, current_env: dict
) -> tuple[list[str], dict[str, str]]:
    current_env["ACCELERATE_USE_PARALLELISM_CONFIG"] = "true"
    names = ["dp_replicate_size", "dp_shard_size", "tp_size", "cp_size", "cp_backend", "sp_size", "sp_backend"]
    if args.parallelism_config_cp_size > 1:
        names.append("cp_comm_strategy")
    if args.parallelism_config_sp_size > 1:
        names += ["sp_seq_length", "sp_seq_length_is_variable", "sp_attn_implementation"]
    _export(current_env, args, "PARALLELISM_CONFIG_", "parallelism_config_", names)
    return current_env


def prepare_deepspeed_cmd_env(args: argparse.Namespace) -> tuple[list[str], dict[str, str]]:
    """The command is None unless DeepSpeed's own launcher is used; torchrun's options are then set on `args`."""
    _resolve_main_process_port(args)
    main_process_ip = args.main_process_ip
    main_process_port = args.main_process_port

    cmd = None
    if args.deepspeed_multinode_launcher is None:
        args.deepspeed_multinode_launcher = DEEPSPEED_MULTINODE_LAUNCHERS[0]
    if args.num_machines > 1 and args.deepspeed_multinode_launcher != DEEPSPEED_MULTINODE_LAUNCHERS[1]:
        cmd = ["deepspeed", "--hostfile", str(args.deepspeed_hostfile)]
        if args.deepspeed_multinode_launcher == "nossh":
            if compare_versions("deepspeed", "<", "0.14.5"):
                raise ValueError("nossh launcher requires DeepSpeed >= 0.14.5")
            cmd += ["--node_rank", str(args.machine_rank), "--no_ssh"]
        else:
            cmd += ["--no_local_rank", "--launcher", str(args.deepspeed_multinode_launcher)]
        if args.deepspeed_exclusion_filter is not None:
            cmd += ["--exclude", str(args.deepspeed_exclusion_filter)]
        elif args.deepspeed_inclusion_filter is not None:
            cmd += ["--include", str(args.deepspeed_inclusion_filter)]
        else:
            cmd += ["--num_gpus", str(args.num_processes // args.num_machines)]
        if main_process_ip:
            cmd += ["--master_addr", str(main_process_ip)]
        cmd += ["--master_port", str(main_process_port)]
        if args.module and args.no_python:
            raise ValueError(_MODULE_AND_NO_PYTHON)
        elif args.module:
            cmd.append("--module")
        elif args.no_python:
            cmd.append("--no_python")
        cmd.append(args.training_script)
        cmd.extend(args.training_script_args)
    else:
        _set_torchrun_args(args)
    _check_port_and_module_flags(args)

    current_env = _launch_env(args, getattr(args, "gpu_ids", "all"))
    current_env["PYTHONPATH"] = env_var_path_add("PYTHONPATH", os.path.abspath("."))
    _set_mixed_precision_env(args, current_env)
    current_env["ACCELERATE_CONFIG_DS_FIELDS"] = str(args.deepspeed_fields_from_accelerate_config).lower()
    current_env["ACCELERATE_USE_DEEPSPEED"] = "true"

    def export(key, value, lower=False):
        if value is not None:
            current_env[f"ACCELERATE_{key}"] = str(value).lower() if lower else str(value)

    export("DEEPSPEED_ZERO_STAGE", args.zero_stage)
    export("GRADIENT_ACCUMULATION_STEPS", args.gradient_accumulation_steps)
    export("GRADIENT_CLIPPING", args.gradient_clipping, lower=True)
    export("DEEPSPEED_OFFLOAD_OPTIMIZER_DEVICE", args.offload_optimizer_device, lower=True)
    export("DEEPSPEED_OFFLOAD_PARAM_DEVICE", args.offload_param_device, lower=True)
    export("DEEPSPEED_ZERO3_INIT", args.zero3_init_flag, lower=True)
    export("DEEPSPEED_ZERO3_SAVE_16BIT_MODEL", args.zero3_save_16bit_model, lower=True)
    export("DEEPSPEED_CONFIG_FILE", args.deepspeed_config_file)
    if args.enable_cpu_affinity:
        current_env["ACCELERATE_CPU_AFFINITY"] = "1"
    export("DEEPSPEED_MOE_LAYER_CLS_NAMES", args.deepspeed_moe_layer_cls_names)
    if args.use_parallelism_config:
        current_env = prepare_extend_env_parallelism_config(args, current_env)
    return cmd, current_env


def prepare_tpu(
    args: argparse.Namespace, current_env: dict[str, str], pod: bool = False
) -> tuple[argparse.Namespace, dict[str, str]]:
    if args.mixed_precision == "bf16" and is_torch_xla_available(check_is_tpu=True):
        current_env["XLA_DOWNCAST_BF16" if args.downcast_bf16 else "XLA_USE_BF16"] = "1"
    if args.debug:
        current_env["ACCELERATE_DEBUG_MODE"] = "true"
    if pod:
        args.vm = args.tpu_vm
        args.tpu = args.tpu_name
    return args, current_env


def _infer_type(text):
    try:
        number = float(text)
    except ValueError:
        return text
    return int(number) if number // 1 == number else number


def _convert_nargs_to_dict(nargs: list[str]) -> dict[str, str]:
    """Parses `--key value` script arguments into hyperparameters, with numbers and booleans converted."""
    parser = argparse.ArgumentParser()
    _, unknown = parser.parse_known_args(nargs)
    for index, argument in enumerate(unknown):
        if argument.startswith(("-", "--")):
            if index + 1 >= len(unknown) or unknown[index + 1].startswith(("-", "--")):
                raise ValueError(
                    "SageMaker doesn’t support argparse actions for `store_true` or `store_false`. Please define explicit types"
                )
            parser.add_argument(argument, type=_infer_type)
    return {
        key: (literal_eval(value) if value in ("True", "False") else value)
        for key, value in vars(parser.parse_args(nargs)).items()
    }


def _read_tsv(path):
    """The first two columns of the lines after the header."""
    with open(path) as file:
        rows = [line.split("\t") for line in file][1:]
    return [(row[0], row[1].strip()) for row in rows]


def prepare_sagemager_args_inputs(
    sagemaker_config: SageMakerConfig, args: argparse.Namespace
) -> tuple[argparse.Namespace, dict[str, Any]]:
    """Returns the arguments of the SageMaker estimator and the inputs of its `fit`; sets the AWS environment."""
    print("Configuring Amazon SageMaker environment")
    os.environ["AWS_DEFAULT_REGION"] = sagemaker_config.region
    if sagemaker_config.profile is not None:
        os.environ["AWS_PROFILE"] = sagemaker_config.profile
    elif args.aws_access_key_id is not None and args.aws_secret_access_key is not None:
        os.environ["AWS_ACCESS_KEY_ID"] = args.aws_access_key_id
        os.environ["AWS_SECRET_ACCESS_KEY"] = args.aws_secret_access_key
    else:
        raise OSError("You need to provide an aws_access_key_id and aws_secret_access_key when not using aws_profile")

    source_dir = os.path.dirname(args.training_script) or "."
    entry_point = os.path.basename(args.training_script)
    if not entry_point.endswith(".py"):
        raise ValueError(f'Your training script should be a python script and not "{entry_point}"')

    print("Converting Arguments to Hyperparameters")
    hyperparameters = _convert_nargs_to_dict(args.training_script_args)

    environment = {
        "ACCELERATE_USE_SAGEMAKER": "true",
        "ACCELERATE_MIXED_PRECISION": _mixed_precision(args),
        "ACCELERATE_DYNAMO_BACKEND": _dynamo_backend(args),
        "ACCELERATE_DYNAMO_MODE": args.dynamo_mode,
        "ACCELERATE_DYNAMO_USE_FULLGRAPH": str(args.dynamo_use_fullgraph),
        "ACCELERATE_DYNAMO_USE_REGIONAL_COMPILATION": str(args.dynamo_use_regional_compilation),
        "ACCELERATE_SAGEMAKER_DISTRIBUTED_TYPE": sagemaker_config.distributed_type.value,
    }
    if args.dynamo_use_dynamic is not None:
        environment["ACCELERATE_DYNAMO_USE_DYNAMIC"] = str(args.dynamo_use_dynamic)
    if args.mixed_precision.lower() == "fp8":
        _set_mixed_precision_env(args, environment)

    distribution = None
    if sagemaker_config.distributed_type == SageMakerDistributedType.DATA_PARALLEL:
        distribution = {"smdistributed": {"dataparallel": {"enabled": True}}}

    sagemaker_inputs = None
    if sagemaker_config.sagemaker_inputs_file is not None:
        print(f"Loading SageMaker Inputs from {sagemaker_config.sagemaker_inputs_file} file")
        sagemaker_inputs = dict(_read_tsv(sagemaker_config.sagemaker_inputs_file))
        print(f"Loaded SageMaker Inputs: {sagemaker_inputs}")

    sagemaker_metrics = None
    if sagemaker_config.sagemaker_metrics_file is not None:
        print(f"Loading SageMaker Metrics from {sagemaker_config.sagemaker_metrics_file} file")
        sagemaker_metrics = [
            {"Name": name, "Regex": regex} for name, regex in _read_tsv(sagemaker_config.sagemaker_metrics_file)
        ]
        print(f"Loaded SageMaker Metrics: {sagemaker_metrics}")

    print("Creating Estimator")
    args = {
        "image_uri": sagemaker_config.image_uri,
        "entry_point": entry_point,
        "source_dir": source_dir,
        "role": sagemaker_config.iam_role_name,
        "transformers_version": sagemaker_config.transformers_version,
        "pytorch_version": sagemaker_config.pytorch_version,
        "py_version": sagemaker_config.py_version,
        "base_job_name": sagemaker_config.base_job_name,
        "instance_count": sagemaker_config.num_machines,
        "instance_type": sagemaker_config.ec2_instance_type,
        "debugger_hook_config": False,
        "distribution": distribution,
        "hyperparameters": hyperparameters,
        "environment": environment,
        "metric_definitions": sagemaker_metrics,
    }
    if sagemaker_config.additional_args is not None:
        args = merge_dicts(sagemaker_config.additional_args, args)
    return args, sagemaker_inputs


def env_var_path_add(env_var_name, path_to_add):
    """The `:`-separated value of the environment variable with `path_to_add` appended."""
    paths = [p for p in os.environ.get(env_var_name, "").split(":") if p]
    return ":".join(paths + [str(path_to_add)])


class PrepareForLaunch:
    """Wraps `launcher` for a process spawner: sets up the environment of process `index` and then calls it."""

    def __init__(self, launcher, distributed_type="NO", debug=False):
        self.launcher = launcher
        self.distributed_type = DistributedType(distributed_type)
        self.debug = debug

    def __call__(self, index, *args):
        if self.debug:
            world_size = int(os.environ.get("WORLD_SIZE"))
            rdv_file = os.environ.get("ACCELERATE_DEBUG_RDV_FILE")
            torch.distributed.init_process_group(
                "gloo",
                rank=index,
                store=torch.distributed.FileStore(rdv_file, world_size),
                world_size=world_size,
            )
        elif self.distributed_type in (
            DistributedType.MULTI_GPU,
            DistributedType.MULTI_MLU,
            DistributedType.MULTI_SDAA,
            DistributedType.MULTI_MUSA,
            DistributedType.MULTI_SUPA,
            DistributedType.MULTI_NPU,
            DistributedType.MULTI_HPU,
            DistributedType.MULTI_XPU,
            DistributedType.MULTI_CPU,
            DistributedType.MULTI_NEURON,
        ):
            os.environ["LOCAL_RANK"] = str(index)
            nproc = int(os.environ.get("NPROC", 1))
            node_rank = int(os.environ.get("NODE_RANK", 0))
            os.environ["RANK"] = str(nproc * node_rank + index)
        os.environ["FORK_LAUNCHED"] = str(1)
        self.launcher(*args)
