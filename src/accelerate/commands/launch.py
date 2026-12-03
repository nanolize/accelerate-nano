#!/usr/bin/env python

# Copyright 2021 The HuggingFace Team. All rights reserved.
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

import argparse
import importlib
import logging
import os
import signal
import subprocess
import sys
import threading
from collections import deque
from contextlib import suppress
from pathlib import Path

import psutil

from accelerate.commands.config import default_config_file, load_config_from_file
from accelerate.commands.config.config_args import SageMakerConfig
from accelerate.commands.config.config_utils import DYNAMO_BACKENDS
from accelerate.commands.utils import CustomArgumentParser
from accelerate.state import get_int_from_env
from accelerate.utils import (
    ComputeEnvironment,
    DistributedType,
    PrepareForLaunch,
    _filter_args,
    check_cuda_p2p_ib_support,
    convert_dict_to_env_variables,
    get_distributed_backend,
    get_physical_cpu_count,
    get_torch_accelerator_backend,
    is_bf16_available,
    is_deepspeed_available,
    is_rich_available,
    is_sagemaker_available,
    is_torch_xla_available,
    patch_environment,
    prepare_deepspeed_cmd_env,
    prepare_multi_gpu_env,
    prepare_sagemager_args_inputs,
    prepare_simple_launcher_cmd_env,
    prepare_tpu,
    str_to_bool,
)
from accelerate.utils.constants import DEEPSPEED_MULTINODE_LAUNCHERS, TORCH_DYNAMO_MODES


if is_rich_available():
    from rich import get_console
    from rich.logging import RichHandler

    FORMAT = "%(message)s"
    logging.basicConfig(format=FORMAT, datefmt="[%X]", handlers=[RichHandler()])


logger = logging.getLogger(__name__)

# A failed child's error message is the last CHILD_STDERR_TAIL_CHUNKS chunks of at most CHILD_STDERR_CHUNK_SIZE bytes.
CHILD_STDERR_CHUNK_SIZE = 8192
CHILD_STDERR_TAIL_CHUNKS = 64

options_to_group = {
    "multi_gpu": "Distributed GPUs",
    "tpu": "TPU",
    "use_deepspeed": "DeepSpeed Arguments",
    "use_fsdp": "FSDP Arguments",
    "use_megatron_lm": "Megatron-LM Arguments",
    "fp8_backend": "FP8 Arguments",
}

_MULTI_DEVICE_TYPES = (
    DistributedType.MULTI_GPU,
    DistributedType.MULTI_NPU,
    DistributedType.MULTI_MLU,
    DistributedType.MULTI_SDAA,
    DistributedType.MULTI_MUSA,
    DistributedType.MULTI_SUPA,
    DistributedType.MULTI_XPU,
    DistributedType.MULTI_HPU,
    DistributedType.MULTI_NEURON,
)


def clean_option(option):
    if "fp8_backend" in option:
        option = "--fp8_backend"
    if option.startswith("--"):
        return option[2:].replace("-", "_")


class CustomHelpFormatter(argparse.HelpFormatter):
    # Shows only the option groups of the platforms that the command line asking for help selects.

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.titles = [
            "Hardware Selection Arguments",
            "Resource Selection Arguments",
            "Training Paradigm Arguments",
            "positional arguments",
            "optional arguments",
        ]

    def add_argument(self, action: argparse.Action):
        args = sys.argv[2:] if "accelerate" in sys.argv[0] and "launch" in sys.argv[1:] else sys.argv[1:]

        if len(args) > 1:
            args = list(map(clean_option, args))
            used_titles = [options_to_group[arg] for arg in args if arg in options_to_group]
            title = action.container.title
            if title not in self.titles + used_titles:
                action.help = argparse.SUPPRESS
            elif title in ("Hardware Selection Arguments", "Training Paradigm Arguments"):
                if set(action.option_strings).isdisjoint(args):
                    action.help = argparse.SUPPRESS
                else:
                    action.help = action.help + " (currently selected)"

        # The hyphenated aliases are not listed.
        action.option_strings = [s for s in action.option_strings if "-" not in s[2:]]
        super().add_argument(action)

    def end_section(self):
        if len(self._current_section.items) < 2:
            self._current_section.items = []
            self._current_section.heading = ""
        super().end_section()


def launch_command_parser(subparsers=None):
    description = "Launch a python script in a distributed scenario. Arguments can be passed in with either hyphens (`--num-processes=2`) or underscores (`--num_processes=2`)"
    options = dict(description=description, add_help=False, allow_abbrev=False, formatter_class=CustomHelpFormatter)
    if subparsers is not None:
        parser = subparsers.add_parser("launch", **options)
        parser.set_defaults(func=launch_command)
    else:
        parser = CustomArgumentParser("Accelerate launch command", **options)

    add = parser.add_argument
    add("-h", "--help", action="help", help="Show this help message and exit.")
    add("--config_file", default=None, help="The config file to use for the default values in the launching script.")
    add(
        "--quiet",
        "-q",
        action="store_true",
        help="Show training errors without the launcher traceback, even with --debug. Applies to single-process, multi-GPU, and DeepSpeed launches.",
    )

    add = parser.add_argument_group(
        "Hardware Selection Arguments", "Arguments for selecting the hardware to be used."
    ).add_argument
    add("--cpu", action="store_true", help="Whether or not to force the training on the CPU.")
    add("--multi_gpu", action="store_true", help="Whether or not this should launch a distributed GPU training.")
    add("--tpu", action="store_true", help="Whether or not this should launch a TPU training.")

    add = parser.add_argument_group(
        "Resource Selection Arguments", "Arguments for fine-tuning how available hardware should be used."
    ).add_argument
    add(
        "--mixed_precision",
        choices=["no", "fp16", "bf16", "fp8"],
        help="Whether or not to use mixed precision training. "
        "Choose between FP16 and BF16 (bfloat16) training. "
        "BF16 training is only supported on Nvidia Ampere GPUs.",
    )
    add("--num_processes", type=int, help="The total number of processes to be launched in parallel.")
    add("--num_machines", type=int, help="The total number of machines used in this training.")
    add(
        "--num_cpu_threads_per_process",
        type=int,
        help="The number of CPU threads per process. Can be tuned for optimal performance.",
    )
    add(
        "--enable_cpu_affinity",
        action="store_true",
        help="Whether or not CPU affinity and balancing should be enabled. Currently only supported on NVIDIA hardware.",
    )
    add(
        "--dynamo_backend",
        choices=["no"] + [b.lower() for b in DYNAMO_BACKENDS],
        help="Choose a backend to optimize your training with dynamo, see more at "
        "https://github.com/pytorch/torchdynamo.",
    )
    add(
        "--dynamo_mode",
        default="default",
        choices=TORCH_DYNAMO_MODES,
        help="Choose a mode to optimize your training with dynamo.",
    )
    add(
        "--dynamo_use_fullgraph",
        action="store_true",
        help="Whether to use full graph mode for dynamo or it is ok to break model into several subgraphs",
    )
    add(
        "--dynamo_use_dynamic",
        default=None,
        action="store_true",
        help="Whether to enable dynamic shape tracing. If not set, `torch.compile` uses its default, which "
        "switches to dynamic shapes after the first recompilation.",
    )
    add("--dynamo_use_regional_compilation", action="store_true", help="Whether to enable regional compilation.")

    add = parser.add_argument_group(
        "Training Paradigm Arguments", "Arguments for selecting which training paradigm to be used."
    ).add_argument
    add("--use_deepspeed", action="store_true", help="Whether to use deepspeed.")
    add("--use_fsdp", action="store_true", help="Whether to use fsdp.")
    add(
        "--use_parallelism_config",
        action="store_true",
        help="Whether to use the parallelism config to configure the N-d distributed training.",
    )
    add("--use_megatron_lm", action="store_true", help="Whether to use Megatron-LM.")

    add = parser.add_argument_group("Distributed GPUs", "Arguments related to distributed GPU training.").add_argument
    add(
        "--gpu_ids",
        help="What GPUs (by id) should be used for training on this machine as a comma-separated list",
    )
    add(
        "--same_network",
        action="store_true",
        help="Whether all machines used for multinode training exist on the same local network.",
    )
    add("--machine_rank", type=int, help="The rank of the machine on which this script is launched.")
    add("--main_process_ip", help="The IP address of the machine of rank 0.")
    add("--main_process_port", type=int, help="The port to use to communicate with the machine of rank 0.")
    add("-t", "--tee", default="0", help="Tee std streams into a log file and also to console.")
    add(
        "--log_dir",
        help="Base directory to use for log files when using torchrun/torch.distributed.run as launcher. "
        "Use with --tee to redirect std streams info log files.",
    )
    add("--role", default="default", help="User-defined role for the workers.")
    add(
        "--rdzv_backend",
        default="static",
        help="The rendezvous method to use, such as 'static' (the default) or 'c10d'",
    )
    add(
        "--rdzv_conf",
        default="",
        help="Additional rendezvous configuration (<key1>=<value1>,<key2>=<value2>,...).",
    )
    add("--max_restarts", type=int, default=0, help="Maximum number of worker group restarts before failing.")
    add(
        "--monitor_interval",
        type=float,
        default=0.1,
        help="Interval, in seconds, to monitor the state of workers.",
    )
    parser.add_argument(
        "-m",
        "--module",
        action="store_true",
        help="Change each process to interpret the launch script as a Python module, executing with the same behavior as 'python -m'.",
    )
    parser.add_argument(
        "--no_python",
        action="store_true",
        help="Skip prepending the training script with 'python' - just execute it directly. Useful when the script is not a Python script.",
    )

    add = parser.add_argument_group("TPU", "Arguments related to TPU.").add_argument
    add(
        "--tpu_cluster",
        action="store_true",
        dest="tpu_use_cluster",
        help="Whether to use a GCP TPU pod for training.",
    )
    add(
        "--no_tpu_cluster",
        action="store_false",
        dest="tpu_use_cluster",
        help="Should not be passed explicitly, this is for internal use only.",
    )
    add(
        "--tpu_use_sudo",
        action="store_true",
        help="Whether to use `sudo` when running the TPU training script in each pod.",
    )
    add(
        "--vm",
        type=str,
        action="append",
        help="List of single Compute VM instance names. "
        "If not provided we assume usage of instance groups. For TPU pods.",
    )
    add(
        "--env",
        type=str,
        action="append",
        help="List of environment variables to set on the Compute VM instances. For TPU pods.",
    )
    add(
        "--main_training_function",
        help="The name of the main function to be executed in your script (only for TPU training).",
    )
    add(
        "--downcast_bf16",
        action="store_true",
        help="Whether when using bf16 precision on TPUs if both float and double tensors are cast to bfloat16 or if double tensors remain as float32.",
    )

    add = parser.add_argument_group("DeepSpeed Arguments", "Arguments related to DeepSpeed.").add_argument
    note = "(useful only when `use_deepspeed` flag is passed)."
    add("--deepspeed_config_file", help="DeepSpeed config file.")
    add(
        "--zero_stage",
        type=int,
        help=f"DeepSpeed's ZeRO optimization stage {note} If unspecified, will default to `2`.",
    )
    add(
        "--offload_optimizer_device",
        help=f"Decides where (none|cpu|nvme) to offload optimizer states {note} "
        "If unspecified, will default to 'none'.",
    )
    add(
        "--offload_param_device",
        help=f"Decides where (none|cpu|nvme) to offload parameters {note} If unspecified, will default to 'none'.",
    )
    add(
        "--offload_optimizer_nvme_path",
        help=f"Decides Nvme Path to offload optimizer states {note} If unspecified, will default to 'none'.",
    )
    add(
        "--offload_param_nvme_path",
        help=f"Decides Nvme Path to offload parameters {note} If unspecified, will default to 'none'.",
    )
    add(
        "--gradient_accumulation_steps",
        type=int,
        help=f"No of gradient_accumulation_steps used in your training script {note} "
        "If unspecified, will default to `1`.",
    )
    add(
        "--gradient_clipping",
        type=float,
        help=f"gradient clipping value used in your training script {note} If unspecified, will default to `1.0`.",
    )
    add(
        "--zero3_init_flag",
        help="Decides Whether (true|false) to enable `deepspeed.zero.Init` for constructing massive models. "
        "Only applicable with DeepSpeed ZeRO Stage-3. If unspecified, will default to `true`.",
    )
    add(
        "--zero3_save_16bit_model",
        help="Decides Whether (true|false) to save 16-bit model weights when using ZeRO Stage-3. "
        "Only applicable with DeepSpeed ZeRO Stage-3. If unspecified, will default to `false`.",
    )
    add("--deepspeed_hostfile", help="DeepSpeed hostfile for configuring multi-node compute resources.")
    add("--deepspeed_exclusion_filter", help="DeepSpeed exclusion filter string when using multi-node setup.")
    add("--deepspeed_inclusion_filter", help="DeepSpeed inclusion filter string when using multi-node setup.")
    add(
        "--deepspeed_multinode_launcher",
        help="DeepSpeed multi-node launcher to use, e.g. `pdsh`, `standard`, `openmpi`, `mvapich`, `mpich`, `slurm`, `nossh` (requires DeepSpeed >= 0.14.5). If unspecified, will default to `pdsh`.",
    )
    add(
        "--deepspeed_moe_layer_cls_names",
        help="comma-separated list of transformer MoE layer class names (case-sensitive) to wrap ,e.g, `MixtralSparseMoeBlock`, `Qwen2MoeSparseMoeBlock`, `JetMoEAttention,JetMoEBlock` ..."
        f" {note}",
    )

    add = parser.add_argument_group("FSDP Arguments", "Arguments related to Fully Shared Data Parallelism.").add_argument
    note = "(useful only when `use_fsdp` flag is passed)."
    add("--fsdp_version", default="1", choices=["1", "2"], help=f"FSDP version to use. {note}")
    add(
        "--fsdp_offload_params",
        default="false",
        help=f"Decides Whether (true|false) to offload parameters and gradients to CPU. {note}",
    )
    add(
        "--fsdp_min_num_params",
        type=int,
        default=int(1e8),
        help=f"FSDP's minimum number of parameters for Default Auto Wrapping. {note}",
    )
    add(
        "--fsdp_sharding_strategy",
        default="FULL_SHARD",
        help="FSDP's sharding strategy. (useful only when `use_fsdp` flag is passed and `fsdp_version=1`).",
    )
    add(
        "--fsdp_reshard_after_forward",
        default="true",
        help=f"FSDP's Reshard After Forward Strategy. {note} Supports either boolean (FSDP2) or `FULL_SHARD | SHARD_GRAD_OP | NO_RESHARD` (FSDP1).",
    )
    add("--fsdp_auto_wrap_policy", help=f"FSDP's auto wrap policy. {note}")
    add(
        "--fsdp_transformer_layer_cls_to_wrap",
        help=f"Transformer layer class name (case-sensitive) to wrap ,e.g, `BertLayer`, `GPTJBlock`, `T5Block` .... {note}",
    )
    add("--fsdp_backward_prefetch", help=f"FSDP's backward prefetch policy. {note}")
    add("--fsdp_state_dict_type", help=f"FSDP's state dict type. {note}")
    add(
        "--fsdp_forward_prefetch",
        default="false",
        help="If True, then FSDP explicitly prefetches the next upcoming "
        "all-gather while executing in the forward pass (useful only when `use_fsdp` flag is passed).",
    )
    add(
        "--fsdp_use_orig_params",
        default="true",
        help="If True, allows non-uniform `requires_grad` during init, which means support for interspersed frozen and trainable parameters."
        f" {note}",
    )
    add(
        "--fsdp_cpu_ram_efficient_loading",
        default="true",
        help="If True, only the first process loads the pretrained model checkpoint while all other processes have empty weights. "
        "Only applicable for 🤗 Transformers. When using this, `--fsdp_sync_module_states` needs to True. "
        f"{note}",
    )
    add(
        "--fsdp_sync_module_states",
        default="true",
        help=f"If True, each individually wrapped FSDP unit will broadcast module parameters from rank 0. {note}",
    )
    add(
        "--fsdp_activation_checkpointing",
        default="false",
        help=f"Decides Whether (true|false) intermediate activations are freed during the forward pass, and a checkpoint is left as a placeholder. {note}",
    )
    add(
        "--fsdp_activation_checkpointing_offload",
        default="false",
        help=f"Decides Whether (true|false) each checkpointed layer's input activation is offloaded to pinned CPU memory during the forward pass and restored on demand during the backward pass. Requires `fsdp_activation_checkpointing` and FSDP2. {note}",
    )

    add = parser.add_argument_group("Megatron-LM Arguments", "Arguments related to Megatron-LM.").add_argument
    note = "(useful only when `use_megatron_lm` flag is passed)."
    true_false = "Decides Whether (true|false) to"
    for name, type_, default, text in (
        ("tp_degree", int, 1, f"Megatron-LM's Tensor Parallelism (TP) degree. {note}"),
        ("use_custom_fsdp", bool, False, f"Whether to use custom FSDP. {note}"),
        ("no_load_optim", bool, False, f"Whether to not load optimizer. {note}"),
        ("eod_mask_loss", bool, False, f"Whether to use eod mask loss. {note}"),
        (
            "overlap_cpu_optimizer_d2h_h2d",
            bool,
            False,
            f"Whether to overlap CPU optimizer step, gradients D2H and updated parameters H2D. {note}",
        ),
        ("no_save_optim", bool, False, f"Whether to not save optimizer. {note}"),
        ("optimizer_cpu_offload", bool, False, f"Whether to use CPU offload for optimizer. {note}"),
        ("use_precision_aware_optimizer", bool, False, f"Whether to use precision aware optimizer. {note}"),
        (
            "decoder_last_pipeline_num_layers",
            int,
            None,
            "Megatron-LM's decoder last pipeline number of layers, default None is even split of transformer layers across all pipeline stages.",
        ),
        ("pp_degree", int, 1, f"Megatron-LM's Pipeline Parallelism (PP) degree. {note}"),
        ("num_micro_batches", int, None, f"Megatron-LM's number of micro batches when PP degree > 1. {note}"),
        ("sequence_parallelism", str, None, f"{true_false} enable Sequence Parallelism when TP degree > 1. {note}"),
        ("recompute_activations", str, None, f"{true_false} enable Selective Activation Recomputation. {note}"),
        (
            "use_distributed_optimizer",
            str,
            None,
            f"{true_false} use distributed optimizer "
            f"which shards optimizer state and gradients across Data Pralellel (DP) ranks. {note}",
        ),
        (
            "gradient_clipping",
            float,
            1.0,
            f"Megatron-LM's gradient clipping value based on global L2 Norm (0 to disable). {note}",
        ),
        ("recompute_granularity", str, None, f"Megatron-LM's recompute granularity (full, selective). {note}"),
        ("recompute_method", str, None, f"Megatron-LM's recompute method (uniform, block). {note}"),
        ("recompute_num_layers", int, None, f"Megatron-LM's number of layers to recompute. {note}"),
        ("attention_backend", str, None, f"{true_false} enable attention backend. {note}"),
        ("expert_model_parallel_size", int, None, f"Megatron-LM's expert model parallel size. {note}"),
        ("context_parallel_size", int, None, f"Megatron-LM's context parallel size. {note}"),
        ("attention_dropout", float, None, f"Megatron-LM's attention dropout rate. {note}"),
        ("hidden_dropout", float, None, f"Megatron-LM's hidden dropout rate. {note}"),
        ("attention_softmax_in_fp32", str, None, f"{true_false} use fp32 for attention softmax. {note}"),
        ("expert_tensor_parallel_size", int, None, f"Megatron-LM's expert tensor parallel size. {note}"),
        ("calculate_per_token_loss", str, None, f"{true_false} calculate per token loss. {note}"),
        ("use_rotary_position_embeddings", str, None, f"{true_false} use rotary position embeddings. {note}"),
    ):
        add(f"--megatron_lm_{name}", type=type_, default=default, help=text)

    add = parser.add_argument_group(
        "FP8 Arguments", "Arguments related to FP8 training (requires `--mixed_precision=fp8`)"
    ).add_argument
    note = "(useful only when `--fp8_backend=te` is passed)."
    add(
        "--fp8_backend",
        choices=["ao", "te"],
        help="Choose a backend to train with FP8 (ao: torchao, te: TransformerEngine)",
    )
    add(
        "--fp8_use_autocast_during_eval",
        action="store_true",
        help=f"Whether to use FP8 autocast during eval mode {note} Generally better metrics are found when this is not passed.",
    )
    add("--fp8_margin", type=int, default=0, help=f"The margin to use for the gradient scaling {note}")
    add(
        "--fp8_interval",
        type=int,
        default=1,
        help=f"The interval to use for how often the scaling factor is recomputed {note}",
    )
    add(
        "--fp8_format",
        default="HYBRID",
        choices=["HYBRID", "E4M3", "E5M2"],
        help=f"The format to use for the FP8 recipe {note}",
    )
    add(
        "--fp8_amax_history_len",
        type=int,
        default=1024,
        help=f"The length of the history to use for the scaling factor computation {note}",
    )
    add(
        "--fp8_amax_compute_algo",
        default="most_recent",
        choices=["max", "most_recent"],
        help=f"The algorithm to use for the scaling factor computation. {note}",
    )
    add(
        "--fp8_override_linear_precision",
        type=lambda x: tuple(map(str_to_bool, x.split(","))),
        default=(False, False, False),
        help=f"Whether or not to execute `fprop`, `dgrad`, and `wgrad` GEMMS in higher precision. Should be passed in a comma-separated string of booleans {note}",
    )
    note = "(useful only when `--fp8_backend=ao` is passed)."
    add(
        "--fp8_enable_fsdp_float8_all_gather",
        default="true",
        type=str_to_bool,
        help=f"Whether to enable FSDP2 float8 all gather {note}",
    )
    add(
        "--fp8_pad_inner_dim",
        default="true",
        type=str_to_bool,
        help=f"Whether to pad the inner dimension for FP8 GEMMs {note}",
    )

    add = parser.add_argument_group("AWS Arguments", "Arguments related to AWS.").add_argument
    add("--aws_access_key_id", help="The AWS_ACCESS_KEY_ID used to launch the Amazon SageMaker training job")
    add("--aws_secret_access_key", help="The AWS_SECRET_ACCESS_KEY used to launch the Amazon SageMaker training job.")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Whether to print out the torch.distributed stack trace when something fails.",
    )
    parser.add_argument(
        "training_script",
        type=str,
        help="The full path to the script to be launched in parallel, followed by all the arguments for the training "
        "script.",
    )

    parser.add_argument_group("MPI Arguments", "Arguments related to mpirun for Multi-CPU").add_argument(
        "--mpirun_hostfile",
        help="Location for a hostfile for using Accelerate to launch a multi-CPU training job with mpirun. This will "
        "get passed to the MPI --hostfile or -f parameter, depending on which MPI program is installed.",
    )

    add = parser.add_argument_group(
        "ParallelismConfig Arguments",
        "Arguments related to the ParallelismConfig used for distributed training.",
    ).add_argument
    add(
        "--parallelism_config_dp_replicate_size",
        type=int,
        default=1,
        help="The number of processes for data parallel training. Defaults to 1 (no data parallelism).",
    )
    add(
        "--parallelism_config_dp_shard_size",
        type=int,
        default=1,
        help="The number of processes for FSDP sharding. Defaults to 1 (No FSDP sharding).",
    )
    add(
        "--parallelism_config_tp_size",
        type=int,
        default=1,
        help="The number of processes for tensor parallel training. Defaults to 1 (no tensor parallelism).",
    )
    add(
        "--parallelism_config_cp_size",
        type=int,
        default=1,
        help="The number of processese for context parallel training. Defaults to 1 (no context parallelism).",
    )
    add(
        "--parallelism_config_cp_backend",
        choices=["torch"],
        default="torch",
        help="Context Parallelism backend: torch (FSDP2) or deepspeed (ALST/Ulysses)",
    )
    add(
        "--parallelism_config_cp_comm_strategy",
        default="allgather",
        help="The communication strategy for context parallel training. Defaults to 'allgather'. Other option is alltoall",
    )
    add(
        "--parallelism_config_sp_size",
        type=int,
        default=1,
        help="The number of processese for context parallel training. Defaults to 1 (no context parallelism).",
    )
    add(
        "--parallelism_config_sp_backend",
        choices=["deepspeed"],
        default="deepspeed",
        help="Sequence Parallelism backend: deepspeed (ALST/Ulysses)",
    )
    add(
        "--parallelism_config_sp_seq_length",
        help="Sequence length for when batches are all of the same length. For variable sequence lengths across batches set `parallelism_config_sp_seq_length_is_variable=True`",
    )
    add(
        "--parallelism_config_sp_seq_length_is_variable",
        type=bool,
        default=True,
        help="If `True` will work with a sequence length that may change between batches, in which case `parallelism_config_sp_seq_length` value can be set to anything divisible by sp size or remain unset. If `False` then `parallelism_config_sp_seq_length` needs to match the batch's sequence length dimension. The default is `True`.",
    )
    add(
        "--parallelism_config_sp_attn_implementation",
        default="sdpa",
        help="Attention implementation to use. Can be one of 'flash_attention_2', 'flash_attention_3', 'sdpa', or a hub-hosted kernel (e.g. 'kernels-community/flash-attn2'). Defaults to `sdpa`.",
    )

    parser.add_argument("training_script_args", nargs=argparse.REMAINDER, help="Arguments of the training script.")
    return parser


def _terminate_process_tree(process):
    processes = [process]
    with suppress(psutil.NoSuchProcess):
        processes += process.children(recursive=True)
    alive = processes
    try:
        for child in processes:
            with suppress(psutil.NoSuchProcess):
                child.terminate()
        _, alive = psutil.wait_procs(processes, timeout=5)
    except (KeyboardInterrupt, SystemExit):
        # A second interruption skips the grace period.
        pass
    finally:
        for child in alive:
            with suppress(psutil.NoSuchProcess):
                child.kill()
        psutil.wait_procs(alive, timeout=5)
        process.wait()


def _run_subprocess(cmd, current_env, quiet):
    # Forwards the child's stderr as it comes and keeps its tail for the error raised on a non-zero exit.
    process = psutil.Popen(cmd, env=current_env, stderr=subprocess.PIPE)
    tail = deque(maxlen=CHILD_STDERR_TAIL_CHUNKS)

    def copy_stderr():
        while chunk := process.stderr.read1(CHILD_STDERR_CHUNK_SIZE):
            sys.stderr.buffer.write(chunk)
            sys.stderr.flush()
            tail.append(chunk)

    def handle_sigterm(signum, frame):
        sys.exit(128 + signum)

    reader = None
    previous_sigterm = None
    try:
        if threading.current_thread() is threading.main_thread():
            previous_sigterm = signal.signal(signal.SIGTERM, handle_sigterm)
        copy_stderr()
        process.wait()
    except (KeyboardInterrupt, SystemExit) as error:
        # Keep draining stderr while the children stop, or they could block on a full pipe.
        reader = threading.Thread(target=copy_stderr, daemon=True)
        reader.start()
        _terminate_process_tree(process)
        reader.join(timeout=5)
        if isinstance(error, KeyboardInterrupt):
            sys.exit(130)
        raise
    finally:
        if previous_sigterm is not None:
            signal.signal(signal.SIGTERM, previous_sigterm)
        if reader is None or not reader.is_alive():
            process.stderr.close()

    if process.returncode == 0:
        return
    if quiet:
        sys.exit(1)
    stderr = b"".join(tail).decode(errors="replace")
    raise subprocess.CalledProcessError(returncode=process.returncode, cmd=cmd, stderr=stderr) from RuntimeError(stderr)


def simple_launcher(args):
    cmd, current_env = prepare_simple_launcher_cmd_env(args)
    _run_subprocess(cmd, current_env, args.quiet)


def _run_torchrun(args):
    import torch.distributed.run as distrib_run
    from torch.distributed.elastic.multiprocessing.api import SignalException
    from torch.distributed.elastic.multiprocessing.errors import ChildFailedError

    debug = getattr(args, "debug", False)
    quiet = getattr(args, "quiet", False)
    args = _filter_args(
        args,
        distrib_run.get_args_parser(),
        ["--training_script", args.training_script, "--training_script_args", args.training_script_args],
    )
    try:
        distrib_run.run(args)
    except KeyboardInterrupt:
        sys.exit(130)
    except SignalException as error:
        sys.exit(128 + error.sigval)
    except Exception as error:
        if isinstance(error, ChildFailedError) and quiet:
            print(error, file=sys.stderr)
            sys.exit(1)
        if not (is_rich_available() and debug and not quiet):
            raise
        console = get_console()
        console.print("\n[bold red]Using --debug, `torch.distributed` Stack Trace:[/bold red]")
        console.print_exception(suppress=[__file__], show_locals=False)
        sys.exit(1)


def _disable_p2p_ib_where_unsupported(current_env):
    if check_cuda_p2p_ib_support():
        return
    missing = [name for name in ("NCCL_P2P_DISABLE", "NCCL_IB_DISABLE") if name not in current_env]
    for name in missing:
        current_env[name] = "1"
    if missing:
        logger.warning(
            "Using RTX 4000 series which doesn't support faster communication speedups. Ensuring P2P and IB communications are disabled."
        )


def multi_gpu_launcher(args):
    current_env = prepare_multi_gpu_env(args)
    _disable_p2p_ib_where_unsupported(current_env)
    with patch_environment(**current_env):
        _run_torchrun(args)


def deepspeed_launcher(args):
    if not is_deepspeed_available():
        raise ImportError("DeepSpeed is not installed => run `pip3 install deepspeed` or build it from source.")
    from deepspeed.launcher.runner import DEEPSPEED_ENVIRONMENT_NAME

    cmd, current_env = prepare_deepspeed_cmd_env(args)
    _disable_p2p_ib_where_unsupported(current_env)

    if args.num_machines > 1 and args.deepspeed_multinode_launcher != DEEPSPEED_MULTINODE_LAUNCHERS[1]:
        with open(DEEPSPEED_ENVIRONMENT_NAME, "a") as f:
            valid_env_items = convert_dict_to_env_variables(current_env)
            if len(valid_env_items) > 1:
                f.writelines(valid_env_items)
        _run_subprocess(cmd, current_env, args.quiet)
    else:
        with patch_environment(**current_env):
            _run_torchrun(args)


def tpu_launcher(args):
    import torch_xla.distributed.xla_multiprocessing as xmp

    if args.no_python:
        raise ValueError("--no_python cannot be used with TPU launcher")

    args, current_env = prepare_tpu(args, {})

    if args.module:
        mod_name = args.training_script
    else:
        script_path = Path(args.training_script)
        sys.path.append(str(script_path.parent.resolve()))
        mod_name = script_path.stem

    mod = importlib.import_module(mod_name)
    if not hasattr(mod, args.main_training_function):
        raise ValueError(
            f"Your training script should have a function named {args.main_training_function}, or you should pass a "
            "different value to `--main_training_function`."
        )

    # The script reads its own arguments from sys.argv.
    sys.argv = [mod.__file__] + args.training_script_args

    main_function = getattr(mod, args.main_training_function)
    with patch_environment(**current_env):
        xmp.spawn(PrepareForLaunch(main_function), args=())


def tpu_pod_launcher(args):
    from torch_xla.distributed import xla_dist

    args, current_env = prepare_tpu(args, {}, True)
    debug = getattr(args, "debug", False)

    new_args = _filter_args(
        args, xla_dist.get_args_parser(), ["--tpu", args.tpu_name, "--positional", "", "--restart-tpuvm-pod-server"]
    )
    new_args.positional = [
        *(["sudo"] if args.tpu_use_sudo else []),
        "accelerate-launch",
        "--tpu",
        "--no_tpu_cluster",
        "--num_machines",
        "1",
        "--mixed_precision",
        "no",
        "--dynamo_backend",
        "no",
        "--num_processes",
        str(args.num_processes),
        "--main_training_function",
        str(args.main_training_function),
        args.training_script,
        *args.training_script_args,
    ]
    bad_flags = ""
    for arg, value in vars(new_args).items():
        if arg.startswith("docker_") and value != "" and value is not None:
            bad_flags += f'{arg}="{value}"\n'
    if bad_flags != "":
        raise ValueError(
            f"Docker containers are not supported for TPU pod launcher currently, please remove the following flags:\n{bad_flags}"
        )
    new_args.env = [f"{k}={v}" for k, v in current_env.items()] + ["ACCELERATE_IN_TPU_POD=1"]
    try:
        xla_dist.resolve_and_execute(new_args)
    except Exception:
        if not (is_rich_available() and debug):
            raise
        console = get_console()
        console.print("\n[bold red]Using --debug, `torch_xla.xla_dist` Stack Trace:[/bold red]")
        console.print_exception(suppress=[__file__], show_locals=False)


def sagemaker_launcher(sagemaker_config: SageMakerConfig, args):
    if not is_sagemaker_available():
        raise ImportError(
            "Please install sagemaker to be able to launch training on Amazon SageMaker with `pip install accelerate[sagemaker]`"
        )
    if args.module or args.no_python:
        raise ValueError(
            "SageMaker requires a python training script file and cannot be used with --module or --no_python"
        )

    from sagemaker.huggingface import HuggingFace

    args, sagemaker_inputs = prepare_sagemager_args_inputs(sagemaker_config, args)
    huggingface_estimator = HuggingFace(**args)
    huggingface_estimator.fit(inputs=sagemaker_inputs)
    print(f"You can find your model data at: {huggingface_estimator.model_data}")


def _validate_launch_command(args):
    """Completes `args` from the config file or with defaults; returns (args, config or None, mixed precision came from the config)."""
    if sum([args.multi_gpu, args.cpu, args.tpu, args.use_deepspeed, args.use_fsdp]) > 1:
        raise ValueError(
            "You can only use one of `--cpu`, `--multi_gpu`, `--tpu`, `--use_deepspeed`, `--use_fsdp` at a time."
        )
    if args.multi_gpu and (args.num_processes is not None) and (args.num_processes < 2):
        raise ValueError("You need to use at least 2 processes to use `--multi_gpu`.")

    if (not args.use_fsdp or args.fsdp_version == 1) and args.use_parallelism_config:
        raise ValueError("You cannot use `--use_parallelism_config` without `--use_fsdp` and `--fsdp_version=2`. ")

    defaults = None
    warned = []
    mp_from_config_flag = False
    if args.config_file is not None or os.path.isfile(default_config_file) and not args.cpu:
        defaults = load_config_from_file(args.config_file)
        if not (
            args.multi_gpu
            or args.tpu
            or args.tpu_use_cluster
            or args.use_deepspeed
            or args.use_fsdp
            or args.use_megatron_lm
        ):
            configured = defaults.distributed_type
            args.use_deepspeed = configured == DistributedType.DEEPSPEED
            args.multi_gpu = configured in _MULTI_DEVICE_TYPES
            args.tpu = configured == DistributedType.XLA
            args.use_fsdp = configured == DistributedType.FSDP
            args.use_megatron_lm = configured == DistributedType.MEGATRON_LM
            args.tpu_use_cluster = defaults.tpu_use_cluster if args.tpu else False
            args.use_parallelism_config = defaults.parallelism_config != {}
        if args.gpu_ids is None:
            args.gpu_ids = "all" if defaults.gpu_ids is None else defaults.gpu_ids

        if args.multi_gpu and args.num_machines is None:
            args.num_machines = defaults.num_machines

        if len(args.gpu_ids.split(",")) < 2 and (args.gpu_ids != "all") and args.multi_gpu and args.num_machines <= 1:
            raise ValueError(
                "Less than two GPU ids were configured and tried to run on multiple GPUs. "
                "Please ensure at least two are specified for `--gpu_ids`, or use `--gpu_ids='all'`."
            )
        if defaults.compute_environment == ComputeEnvironment.LOCAL_MACHINE:
            # Explicit command line values win over the config file.
            prefixes = {"fsdp_config": "fsdp", "fp8_config": "fp8", "dynamo_config": "dynamo_"}
            for name, attr in defaults.__dict__.items():
                if isinstance(attr, dict):
                    prefix = prefixes.get(name)
                    for key, value in attr.items():
                        if prefix and not key.startswith(prefix):
                            key = f"{prefix.rstrip('_')}_{key}"
                        if hasattr(args, "nondefault") and key not in args.nondefault:
                            setattr(args, key, value)
                elif (
                    name not in ["compute_environment", "mixed_precision", "distributed_type"]
                    and getattr(args, name, None) is None
                ):
                    setattr(args, name, attr)
        if not args.debug:
            args.debug = defaults.debug

        if not args.mixed_precision:
            if defaults.mixed_precision is None:
                args.mixed_precision = "no"
            else:
                args.mixed_precision = defaults.mixed_precision
                mp_from_config_flag = True
        else:
            native_amp = is_bf16_available(True)
            if (
                args.mixed_precision == "bf16"
                and not native_amp
                and not (args.tpu and is_torch_xla_available(check_is_tpu=True))
            ):
                raise ValueError("bf16 mixed precision requires PyTorch >= 1.10 and a supported device.")

        if args.dynamo_backend is None:
            args.dynamo_backend = "no"
        if args.num_processes == -1:
            raise ValueError("You need to manually pass in `--num_processes` using this config yaml.")
    else:
        device_count = 0
        if not args.cpu:
            device_type, device_module = get_torch_accelerator_backend()
            if get_distributed_backend(device_type) is not None:
                device_count = device_module.device_count()
        if args.num_processes is None:
            args.num_processes = max(device_count, 1)
            warned.append(f"\t`--num_processes` was set to a value of `{args.num_processes}`")
        if args.debug is None:
            args.debug = False
        if not args.multi_gpu and args.num_processes > 1 and device_count > 1:
            warned.append(
                "\t\tMore than one GPU was found, enabling multi-GPU training.\n"
                "\t\tIf this was unintended please pass in `--num_processes=1`."
            )
            args.multi_gpu = True
        if args.num_machines is None:
            warned.append("\t`--num_machines` was set to a value of `1`")
            args.num_machines = 1
        if args.mixed_precision is None:
            warned.append("\t`--mixed_precision` was set to a value of `'no'`")
            args.mixed_precision = "no"
        if not hasattr(args, "use_cpu"):
            args.use_cpu = args.cpu
        if args.dynamo_backend is None:
            warned.append("\t`--dynamo_backend` was set to a value of `'no'`")
            args.dynamo_backend = "no"
    if args.debug:
        logger.debug("Running script in debug mode, expect distributed operations to be slightly slower.")

    on_sagemaker = defaults is not None and defaults.compute_environment == ComputeEnvironment.AMAZON_SAGEMAKER
    if not on_sagemaker and args.num_cpu_threads_per_process is None:
        args.num_cpu_threads_per_process = get_int_from_env(["OMP_NUM_THREADS"], 1)
        if args.use_cpu and args.num_processes >= 1 and get_int_from_env(["OMP_NUM_THREADS"], 0) == 0:
            local_size = get_int_from_env(
                ["MPI_LOCALNRANKS", "OMPI_COMM_WORLD_LOCAL_SIZE", "MV2_COMM_WORLD_LOCAL_SIZE"],
                max(int(args.num_processes / args.num_machines), 1),
            )
            threads_per_process = int(get_physical_cpu_count() / local_size)
            if threads_per_process > 1:
                args.num_cpu_threads_per_process = threads_per_process
                warned.append(
                    f"\t`--num_cpu_threads_per_process` was set to `{args.num_cpu_threads_per_process}` to improve out-of-box performance when training on CPUs"
                )

    if any(warned):
        logger.warning(
            "The following values were not passed to `accelerate launch` and had defaults used instead:\n"
            + "\n".join(warned)
            + "\nTo avoid this warning pass in values for each of the problematic parameters or run `accelerate config`."
        )
    return args, defaults, mp_from_config_flag


def launch_command(args):
    args, defaults, mp_from_config_flag = _validate_launch_command(args)
    if args.use_deepspeed and not args.cpu:
        fields = list(defaults.deepspeed_config.keys()) if defaults else []
        if mp_from_config_flag:
            fields.append("mixed_precision")
        args.deepspeed_fields_from_accelerate_config = ",".join(fields)
        deepspeed_launcher(args)
    elif (args.use_fsdp or args.use_megatron_lm or args.multi_gpu) and not args.cpu:
        multi_gpu_launcher(args)
    elif args.tpu and not args.cpu:
        if args.tpu_use_cluster:
            tpu_pod_launcher(args)
        else:
            tpu_launcher(args)
    elif defaults is not None and defaults.compute_environment == ComputeEnvironment.AMAZON_SAGEMAKER:
        sagemaker_launcher(defaults, args)
    else:
        simple_launcher(args)


def main():
    launch_command(launch_command_parser().parse_args())


if __name__ == "__main__":
    main()
