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

import os

from ...utils import (
    ComputeEnvironment,
    DistributedType,
    get_torch_accelerator_backend,
    is_deepspeed_available,
    is_fp8_available,
    is_mps_available,
    is_torchao_available,
    is_transformer_engine_available,
    is_transformers_available,
)
from ...utils.constants import (
    DEEPSPEED_MULTINODE_LAUNCHERS,
    FSDP2_STATE_DICT_TYPE,
    FSDP_AUTO_WRAP_POLICY,
    FSDP_BACKWARD_PREFETCH,
    FSDP_SHARDING_STRATEGY,
    FSDP_STATE_DICT_TYPE,
)
from .config_args import ClusterConfig
from .config_utils import (
    _ask_choice,
    _ask_dynamo_config,
    _ask_field,
    _ask_int,
    _ask_options,
    _ask_yes_no,
    _convert_distributed_mode,
    _convert_fp8_backend,
    _convert_mixed_precision,
)


_MULTI_ACCELERATOR_TYPES = [
    DistributedType.MULTI_GPU,
    DistributedType.MULTI_MLU,
    DistributedType.MULTI_SDAA,
    DistributedType.MULTI_MUSA,
    DistributedType.MULTI_SUPA,
    DistributedType.MULTI_NPU,
    DistributedType.MULTI_XPU,
    DistributedType.MULTI_HPU,
    DistributedType.MULTI_NEURON,
]


def _ask_deepspeed_config(num_machines):
    """Returns (DeepSpeed config, whether it names a DeepSpeed config file)."""
    config = {}
    use_deepspeed_config = _ask_yes_no("Do you want to specify a json file to a DeepSpeed config? [yes/NO]: ")
    if use_deepspeed_config:
        config["deepspeed_config_file"] = _ask_field(
            "Please enter the path to the json DeepSpeed config file: ", str, default="none"
        )
    else:
        config["zero_stage"] = _ask_options(
            "What should be your DeepSpeed's ZeRO optimization stage?", [0, 1, 2, 3], int, default=2
        )

        deepspeed_devices = ["none", "cpu", "nvme"]
        if config["zero_stage"] >= 2:
            config["offload_optimizer_device"] = _ask_choice("Where to offload optimizer states?", deepspeed_devices)
            config["offload_param_device"] = _ask_choice("Where to offload parameters?", deepspeed_devices)
            if config["offload_param_device"] == "nvme":
                config["offload_param_nvme_path"] = _ask_field(
                    "Nvme Path to offload parameters?", str, default="/nvme"
                )
            if config["offload_optimizer_device"] == "nvme":
                config["offload_optimizer_nvme_path"] = _ask_field(
                    "Nvme Path to offload optimizer states?", str, default="/nvme"
                )
        config["gradient_accumulation_steps"] = _ask_field(
            "How many gradient accumulation steps you're passing in your script? [1]: ", int, default=1
        )
        if _ask_yes_no("Do you want to use gradient clipping? [yes/NO]: "):
            config["gradient_clipping"] = _ask_field("What is the gradient clipping value? [1.0]: ", float, default=1.0)
        if config["zero_stage"] == 3:
            config["zero3_save_16bit_model"] = _ask_yes_no(
                "Do you want to save 16-bit model weights when using ZeRO Stage-3? [yes/NO]: "
            )
    config["zero3_init_flag"] = _ask_yes_no(
        "Do you want to enable `deepspeed.zero.Init` when using ZeRO Stage-3 for constructing massive models? [yes/NO]: "
    )
    if config["zero3_init_flag"] and not is_transformers_available():
        raise Exception(
            "When `zero3_init_flag` is set, it requires Transformers to be installed. "
            "Please run `pip3 install transformers`."
        )
    if _ask_yes_no("Do you want to enable Mixture-of-Experts training (MoE)? [yes/NO]: "):
        config["deepspeed_moe_layer_cls_names"] = _ask_field(
            "Specify the comma-separated list of transformers MoE layer class names (case-sensitive), e.g : "
            " `MixtralSparseMoeBlock`, `Qwen2MoeSparseMoeBlock`, `JetMoEAttention,JetMoEBlock` ... : ",
            str,
        )

    if num_machines > 1:
        config["deepspeed_multinode_launcher"] = _ask_choice(
            "Which Type of launcher do you want to use?", DEEPSPEED_MULTINODE_LAUNCHERS
        )
        # the standard launcher takes no hostfile
        if config["deepspeed_multinode_launcher"] != DEEPSPEED_MULTINODE_LAUNCHERS[1]:
            config["deepspeed_hostfile"] = _ask_field(
                "DeepSpeed configures multi-node compute resources with hostfile. "
                "Each row is of the format `hostname slots=[num_gpus]`, e.g., `localhost slots=2`; "
                "for more information please refer official [documentation]"
                "(https://www.deepspeed.ai/getting-started/#resource-configuration-multi-node). "
                "Please specify the location of hostfile: ",
                str,
            )
            if _ask_yes_no("Do you want to specify exclusion filter string? [yes/NO]: "):
                config["deepspeed_exclusion_filter"] = _ask_field("DeepSpeed exclusion filter string: ", str)
            if _ask_yes_no("Do you want to specify inclusion filter string? [yes/NO]: "):
                config["deepspeed_inclusion_filter"] = _ask_field("DeepSpeed inclusion filter string: ", str)
    return config, use_deepspeed_config


def _ask_fsdp_config():
    config = {}
    # the menu shows the versions 1 and 2 as the options 0 and 1
    fsdp_version = config["fsdp_version"] = _ask_options(
        "What should be your FSDP version? [2]: ", [1, 2], lambda x: int(x) + 1, default=1
    )
    is_v1 = fsdp_version == 1

    if is_v1:
        config["fsdp_reshard_after_forward"] = _ask_choice(
            "What should be your sharding strategy?", FSDP_SHARDING_STRATEGY
        )
    else:
        config["fsdp_reshard_after_forward"] = _ask_yes_no(
            "Do you want to enable resharding after forward? [YES/no]: ", default=True
        )

    config["fsdp_offload_params"] = _ask_yes_no(
        "Do you want to offload parameters and gradients to CPU? [yes/NO]: "
    )

    config["fsdp_auto_wrap_policy"] = _ask_choice("What should be your auto wrap policy?", FSDP_AUTO_WRAP_POLICY)
    if config["fsdp_auto_wrap_policy"] == FSDP_AUTO_WRAP_POLICY[0]:
        use_no_split_modules = _ask_yes_no(
            "Do you want to use the model's `_no_split_modules` to wrap. Only applicable for 🤗 Transformers [yes/NO]: "
        )
        if not use_no_split_modules:
            config["fsdp_transformer_layer_cls_to_wrap"] = _ask_field(
                "Specify the comma-separated list of transformer layer class names (case-sensitive) to wrap ,e.g, :"
                "`BertLayer`, `GPTJBlock`, `T5Block`, `BertLayer,BertEmbeddings,BertSelfOutput` ...? : ",
                str,
            )
    elif config["fsdp_auto_wrap_policy"] == FSDP_AUTO_WRAP_POLICY[1]:
        config["fsdp_min_num_params"] = _ask_field(
            "What should be your FSDP's minimum number of parameters for Default Auto Wrapping Policy? [1e8]: ",
            int,
            default=100000000,
        )
    if is_v1:
        config["fsdp_backward_prefetch"] = _ask_choice(
            "What should be your FSDP's backward prefetch policy?", FSDP_BACKWARD_PREFETCH
        )
    config["fsdp_state_dict_type"] = _ask_choice(
        "What should be your FSDP's state dict type?", FSDP_STATE_DICT_TYPE if is_v1 else FSDP2_STATE_DICT_TYPE
    )
    if is_v1:
        config["fsdp_forward_prefetch"] = _ask_yes_no(
            "Do you want to enable FSDP's forward prefetch policy? [yes/NO]: "
        )
        config["fsdp_use_orig_params"] = _ask_yes_no(
            "Do you want to enable FSDP's `use_orig_params` feature? [YES/no]: ", default=True
        )
    config["fsdp_cpu_ram_efficient_loading"] = _ask_yes_no(
        "Do you want to enable CPU RAM efficient model loading? Only applicable for 🤗 Transformers models. [YES/no]: ",
        default=True,
    )
    if is_v1:
        # RAM efficient loading needs the module states synchronized
        config["fsdp_sync_module_states"] = config["fsdp_cpu_ram_efficient_loading"] or _ask_yes_no(
            "Do you want each individually wrapped FSDP unit to broadcast module parameters from rank 0 at the start? [YES/no]: ",
            default=True,
        )
    config["fsdp_activation_checkpointing"] = _ask_yes_no(
        "Do you want to enable FSDP activation checkpointing? [yes/NO]: "
    )
    return config


def _ask_parallelism_config():
    config = {}
    if _ask_yes_no("Do you want to use the parallelism config? [yes/NO]: "):
        prefix = "parallelism_config_"
        config[prefix + "dp_replicate_size"] = _ask_int("What is the data parallelism replicate size? [1]: ")
        config[prefix + "dp_shard_size"] = _ask_int("What is the FSDP shard size? [1]: ")
        config[prefix + "tp_size"] = _ask_int("What is the tensor parallelism size? [1]: ")
        config[prefix + "cp_size"] = _ask_int("What is the context parallelism size? [1]: ")
        if config[prefix + "cp_size"] > 1:
            config[prefix + "cp_comm_strategy"] = _ask_choice(
                "What is the compute parallelism communication strategy?", ["allgather", "alltoall"]
            )
    return config


def _ask_megatron_lm_config():
    config = {}
    prefix = "megatron_lm_"
    config[prefix + "tp_degree"] = _ask_int("What is the Tensor Parallelism degree/size? [1]:")
    if config[prefix + "tp_degree"] > 1:
        config[prefix + "sequence_parallelism"] = _ask_yes_no(
            "Do you want to enable Sequence Parallelism? [YES/no]: ", default=True
        )

    config[prefix + "pp_degree"] = _ask_int("What is the Pipeline Parallelism degree/size? [1]:")
    if config[prefix + "pp_degree"] > 1:
        config[prefix + "num_micro_batches"] = _ask_int("What is the number of micro-batches? [1]:")

    config[prefix + "recompute_activations"] = _ask_yes_no(
        "Do you want to enable selective activation recomputation? [YES/no]: ", default=True
    )
    config[prefix + "use_distributed_optimizer"] = _ask_yes_no(
        "Do you want to use distributed optimizer "
        "which shards optimizer state and gradients across data parallel ranks? [YES/no]: ",
        default=True,
    )
    config[prefix + "gradient_clipping"] = _ask_field(
        "What is the gradient clipping value based on global L2 Norm (0 to disable)? [1.0]: ", float, default=1.0
    )
    return config


def _ask_fp8_config():
    if not is_fp8_available():
        raise ValueError("FP8 (either torchao or Transformer Engine) is not installed on this machine.")
    config = {"backend": _ask_options("Which FP8 backend do you want to use?", ["ao", "te"], _convert_fp8_backend)}
    if config["backend"] == "TE":
        if not is_transformer_engine_available():
            raise ValueError("TransformersEngine was selected, but it is not installed on this machine.")
        config["use_autocast_during_eval"] = _ask_yes_no(
            "Do you want to use FP8 autocast during eval mode? Generally better metrics are found when this is disabled [yes/NO]: ",
            error_message=None,
        )
        config["margin"] = _ask_field("What margin should be used for gradient scaling? [0]: ", int, default=0)
        config["interval"] = _ask_field(
            "What interval should be used for how often the scaling factor is recomputed? [1]: ", int, default=1
        )
        config["fp8_format"] = _ask_choice("Which weight format should be used?", ["HYBRID", "E4M3", "E5M2"])
        config["amax_history_length"] = _ask_field(
            "What length of history should be used for the amax scaling factor computation? [1024]: ",
            int,
            default=1024,
        )
        config["amax_compute_algorithm"] = _ask_choice(
            "Which algorithm should be used for the amax scaling factor computation?", ["max", "most_recent"]
        )
        config["override_linear_precision"] = (False, False, False)
        if _ask_yes_no(
            "Do you want to execute `fprop`, `dgrad`, and `wgrad` GEMMS in higher precision? [yes/NO]: ",
            error_message=None,
        ):
            config["override_linear_precision"] = tuple(
                _ask_yes_no(f"Should `{gemm}` be executed in higher precision? [yes/NO]: ", error_message=None)
                for gemm in ("fprop", "dgrad", "wgrad")
            )
    elif config["backend"] == "AO":
        if not is_torchao_available():
            raise ValueError("torchao was selected, but it is not installed on this machine.")
        config["enable_fsdp_float8_all_gather"] = _ask_yes_no(
            "Do you want to enable FSDP2 float8 all gather? This is recommended for better performance if using FSDP2. [YES/no]: ",
            default=True,
            error_message=None,
        )
        config["pad_inner_dim"] = _ask_yes_no(
            "Do you want to pad the inner dimension of weight matrices before float8 matmuls? This is required for _scaled_mm which has strict alignment requirements. Note: padding may cause memory spikes. [YES/no]: ",
            default=True,
            error_message=None,
        )
    return config


def _ask_tpu_cluster():
    """The answers about a TPU cluster, as arguments of `ClusterConfig`."""
    config = {
        "tpu_name": _ask_field(
            "What is the name of your TPU cluster? ",
            default=None,
            error_message="Please enter the name of your TPU cluster.",
        ),
        "tpu_zone": _ask_field(
            "What is the zone of your TPU cluster? ",
            default=None,
            error_message="Please enter the zone of your TPU cluster.",
        ),
        "tpu_use_sudo": _ask_field(
            "To run a python script in a TPU pod, should `sudo` be used? [yes/NO]: ",
            default=False,
            error_message="Please enter yes or no.",
        ),
    }
    if _ask_yes_no("Do you have code you wish to run on startup in each pod? [yes/NO]: "):
        if _ask_yes_no("Is this code located in a bash script? [yes/NO]: "):
            config["command_file"] = os.path.abspath(
                _ask_field(
                    "What is the path to your bash script? ",
                    default=None,
                    error_message="Please enter the path to your bash script.",
                )
            )
        else:
            print("Please enter each command separately you wish to run on startup in each pod.")
            config["commands"] = []
            another_command = True
            while another_command:
                config["commands"].append(
                    _ask_field(
                        "Please enter a single command to be ran ",
                        default=None,
                        error_message="Please enter the commands you wish to run on startup in each pod as a single string.",
                    )
                )
                another_command = _ask_yes_no("Do you wish to add another command? [yes/NO]: ")
    config["tpu_vm"] = _ask_field(
        "If not using an instance group, what are the names of the Compute VM instances to be used, separated by a comma: ",
        default="",
    ).split(",")
    config["tpu_env"] = _ask_field(
        "What environment variables do you wish to set in each pod, separated by a comma: ",
        default="",
    ).split(",")
    return config


def get_cluster_input():
    distributed_type = _ask_options(
        "Which type of machine are you using?",
        [
            "No distributed training",
            "multi-CPU",
            "multi-XPU",
            "multi-HPU",
            "multi-GPU",
            "multi-NPU",
            "multi-MLU",
            "multi-SDAA",
            "multi-MUSA",
            "multi-NEURON",
            "TPU",
            "multi-SUPA",
        ],
        _convert_distributed_mode,
    )

    machine_rank = 0
    num_machines = 1
    main_process_ip = None
    main_process_port = None
    rdzv_backend = "static"
    same_network = True
    debug = False

    if distributed_type in _MULTI_ACCELERATOR_TYPES + [DistributedType.MULTI_CPU]:
        num_machines = _ask_field(
            "How many different machines will you use (use more than 1 for multi-node training)? [1]: ",
            int,
            default=1,
        )
        if num_machines > 1:
            machine_rank = _ask_options("What is the rank of this machine?", list(range(num_machines)), int)
            main_process_ip = _ask_field("What is the IP address of the machine that will host the main process? ")
            main_process_port = _ask_field(
                "What is the port you will use to communicate with the main process? ", int
            )
            same_network = _ask_yes_no(
                "Are all the machines on the same local network? Answer `no` if nodes are on the cloud and/or on different network hosts [YES/no]: ",
                default=True,
            )
            if not same_network:
                rdzv_backend = _ask_field(
                    "What rendezvous backend will you use? ('static', 'c10d', ...): ", default="static"
                )
        debug = _ask_yes_no(
            "Should distributed operations be checked while running for errors? This can avoid timeout issues but will be slower. [yes/NO]: "
        )

    if distributed_type == DistributedType.NO:
        use_cpu = _ask_yes_no(
            "Do you want to run your training on CPU only (even if a GPU / Apple Silicon / Ascend NPU device is available)? [yes/NO]:"
        )
    else:
        use_cpu = distributed_type == DistributedType.MULTI_CPU

    mpirun_config = {}
    if distributed_type == DistributedType.MULTI_CPU and _ask_yes_no(
        "Do you want accelerate to launch mpirun? [yes/NO]: "
    ):
        mpirun_hostfile = _ask_field(
            "Please enter the path to the hostfile to use with mpirun [~/hostfile]: ", str, default="~/hostfile"
        )
        mpirun_config["mpirun_hostfile"] = os.path.expanduser(mpirun_hostfile.strip())

    dynamo_config, use_dynamo = _ask_dynamo_config()

    use_mps = not use_cpu and is_mps_available()
    deepspeed_config = {}
    use_deepspeed_config = False
    if distributed_type in _MULTI_ACCELERATOR_TYPES + [DistributedType.NO] and not use_mps:
        if _ask_yes_no("Do you want to use DeepSpeed? [yes/NO]: "):
            if distributed_type is DistributedType.MULTI_NEURON:
                raise RuntimeError("DeepSpeed is not supported on Neuron devices.")
            distributed_type = DistributedType.DEEPSPEED
            assert is_deepspeed_available(), (
                "DeepSpeed is not installed => run `pip3 install deepspeed` or build it from source"
            )
            deepspeed_config, use_deepspeed_config = _ask_deepspeed_config(num_machines)

    fsdp_config = {}
    if distributed_type in _MULTI_ACCELERATOR_TYPES:
        if _ask_yes_no("Do you want to use FullyShardedDataParallel? [yes/NO]: "):
            if distributed_type is DistributedType.MULTI_NEURON:
                raise NotImplementedError("FSDP is not currently supported on Neuron devices.")
            distributed_type = DistributedType.FSDP
            fsdp_config = _ask_fsdp_config()

    parallelism_config = {}
    if fsdp_config.get("fsdp_version", 1) == 2:
        parallelism_config = _ask_parallelism_config()

    megatron_lm_config = {}
    if distributed_type == DistributedType.MULTI_GPU and _ask_yes_no(
        "Do you want to use Megatron-LM ? [yes/NO]: "
    ):
        distributed_type = DistributedType.MEGATRON_LM
        megatron_lm_config = _ask_megatron_lm_config()

    if distributed_type in _MULTI_ACCELERATOR_TYPES + [DistributedType.MULTI_CPU, DistributedType.XLA]:
        machine_type = str(distributed_type).split(".")[1].replace("MULTI_", "")
        if machine_type in ["TPU", "NEURON"]:
            machine_type += " cores"
        elif machine_type == "CPU":
            machine_type = "processes"
        else:
            machine_type += "(s)"
        num_processes = _ask_int(f"How many {machine_type} should be used for distributed training? [1]:")
    elif distributed_type in [DistributedType.FSDP, DistributedType.DEEPSPEED, DistributedType.MEGATRON_LM]:
        num_processes = _ask_int("How many GPU(s) should be used for distributed training? [1]:")
    else:
        num_processes = 1

    if (distributed_type == DistributedType.MULTI_GPU) and (num_machines == 1) and (num_processes == 1):
        raise ValueError(
            f"Specified distributed type {distributed_type} but only using 1 GPU on a single machine. Please select `No distributed training` for the type of machine you are using."
        )

    uses_accelerator = not use_cpu and not use_mps
    gpu_ids = None
    if distributed_type in _MULTI_ACCELERATOR_TYPES + [DistributedType.NO] and uses_accelerator:
        device_type, _ = get_torch_accelerator_backend()
        if device_type is None:
            machine_type = "CPU(s)"
        elif device_type == "cuda":
            machine_type = "GPU(s)"
        else:
            machine_type = f"{device_type.upper()}(s)"
        gpu_ids = _ask_field(
            f"What {machine_type} (by id) should be used for training on this machine as a comma-separated list? [all]:",
            default="all",
        )

    # CPU affinity is only supported on NVIDIA hardware for now
    enable_cpu_affinity = False
    if distributed_type in (DistributedType.NO, DistributedType.MULTI_GPU) and uses_accelerator:
        enable_cpu_affinity = _ask_yes_no(
            "Would you like to enable numa efficiency? (Currently only supported on NVIDIA hardware). [yes/NO]: "
        )

    fp8_config = None
    main_training_function = "main"
    tpu_config = {"tpu_env": []}
    tpu_use_cluster = False
    if distributed_type == DistributedType.XLA:
        mixed_precision = "no"
        main_training_function = _ask_field(
            "What is the name of the function in your script that should be launched in all parallel scripts? [main]: ",
            default="main",
        )
        tpu_use_cluster = _ask_yes_no("Are you using a TPU cluster? [yes/NO]: ")
        if tpu_use_cluster:
            tpu_config = _ask_tpu_cluster()
    elif distributed_type == DistributedType.DEEPSPEED and use_deepspeed_config:
        # the DeepSpeed config file sets the precision
        mixed_precision = None
    else:
        mixed_precision = _ask_options(
            "Do you wish to use mixed precision?",
            ["no", "fp16", "bf16", "fp8"],
            _convert_mixed_precision,
        )
        if mixed_precision == "fp8":
            fp8_config = _ask_fp8_config()

    if use_dynamo and mixed_precision == "no" and not use_cpu:
        print(
            "Torch dynamo used without mixed precision requires TF32 to be efficient. Accelerate will enable it by default when launching your scripts."
        )

    tpu_downcast_bf16 = "no"
    if distributed_type == DistributedType.XLA and mixed_precision == "bf16":
        tpu_downcast_bf16 = _ask_field(
            "Should `torch.float` be cast as `bfloat16` and `torch.double` remain `float32` on TPUs?", default="no"
        )

    return ClusterConfig(
        compute_environment=ComputeEnvironment.LOCAL_MACHINE,
        distributed_type=distributed_type,
        num_processes=num_processes,
        gpu_ids=gpu_ids,
        mixed_precision=mixed_precision,
        downcast_bf16=tpu_downcast_bf16,
        machine_rank=machine_rank,
        num_machines=num_machines,
        main_process_ip=main_process_ip,
        main_process_port=main_process_port,
        main_training_function=main_training_function,
        fp8_config=fp8_config,
        deepspeed_config=deepspeed_config,
        fsdp_config=fsdp_config,
        parallelism_config=parallelism_config,
        megatron_lm_config=megatron_lm_config,
        mpirun_config=mpirun_config,
        use_cpu=use_cpu,
        rdzv_backend=rdzv_backend,
        same_network=same_network,
        tpu_use_cluster=tpu_use_cluster,
        dynamo_config=dynamo_config,
        debug=debug,
        enable_cpu_affinity=enable_cpu_affinity,
        **tpu_config,
    )
