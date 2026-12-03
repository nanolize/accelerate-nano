# Copyright 2022 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0; see the LICENSE file of the repository.

import argparse
import copy
import enum
import functools
import logging
import os
import warnings
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional, Union, get_args

import torch

from .constants import (
    BETA_TP_AVAILABLE_TRANSFORMERS_VERSION,
    FSDP_AUTO_WRAP_POLICY,
    FSDP_BACKWARD_PREFETCH,
    FSDP_SHARDING_STRATEGY,
)
from .environment import clear_environment, parse_flag_from_env, str_to_bool
from .imports import (
    get_torch_accelerator_backend,
    is_hpu_available,
    is_rocm_available,
    is_torchao_available,
    is_transformer_engine_available,
)
from .versions import compare_versions, is_torch_version


if TYPE_CHECKING:
    from torchao.float8 import Float8LinearConfig

logger = logging.getLogger(__name__)

_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def _env_flag(name, default="False"):
    return str_to_bool(os.environ.get(name, default)) == 1


def _env_true(name, default):
    return os.environ.get(name, default).lower() == "true"


class KwargsHandler:
    def to_dict(self):
        return copy.deepcopy(self.__dict__)

    def to_kwargs(self):
        # Only the attributes that differ from those of an instance built without arguments or environment.
        with clear_environment():
            defaults = self.__class__().to_dict()
        return {k: v for k, v in self.to_dict().items() if defaults[k] != v}


class EnumWithContains(enum.EnumMeta):
    def __contains__(cls, item):
        try:
            cls(item)
        except ValueError:
            return False
        return True


class BaseEnum(enum.Enum, metaclass=EnumWithContains):
    def __str__(self):
        return self.value

    @classmethod
    def list(cls):
        return list(map(str, cls))


@dataclass
class AutocastKwargs(KwargsHandler):
    enabled: bool = True
    cache_enabled: Optional[bool] = None


class DDPCommunicationHookType(BaseEnum):
    NO = "no"
    FP16 = "fp16"
    BF16 = "bf16"
    POWER_SGD = "power_sgd"
    BATCHED_POWER_SGD = "batched_power_sgd"


@dataclass
class DistributedDataParallelKwargs(KwargsHandler):
    dim: int = 0
    broadcast_buffers: bool = True
    bucket_cap_mb: int = 25
    find_unused_parameters: bool = False
    check_reduction: bool = False
    gradient_as_bucket_view: bool = False
    static_graph: bool = False

    comm_hook: DDPCommunicationHookType = DDPCommunicationHookType.NO
    comm_wrapper: Literal[
        DDPCommunicationHookType.NO, DDPCommunicationHookType.FP16, DDPCommunicationHookType.BF16
    ] = DDPCommunicationHookType.NO
    comm_state_option: dict = field(default_factory=dict)

    def to_dict(self, ignore_keys=("comm_hook", "comm_wrapper", "comm_state_option")):
        return {k: v for k, v in super().to_dict().items() if k not in ignore_keys}

    def register_comm_hook(self, model):
        from torch.distributed.algorithms.ddp_comm_hooks import default_hooks, powerSGD_hook

        kinds = DDPCommunicationHookType
        hook = {
            kinds.FP16: default_hooks.fp16_compress_hook,
            kinds.BF16: default_hooks.bf16_compress_hook,
            kinds.POWER_SGD: powerSGD_hook.powerSGD_hook,
            kinds.BATCHED_POWER_SGD: powerSGD_hook.batched_powerSGD_hook,
        }.get(self.comm_hook)
        wrapper = {
            kinds.FP16: default_hooks.fp16_compress_wrapper,
            kinds.BF16: default_hooks.bf16_compress_wrapper,
        }.get(self.comm_wrapper)
        if not hook:
            return
        if wrapper:
            hook = wrapper(hook)
        state = None
        if self.comm_hook in (kinds.POWER_SGD, kinds.BATCHED_POWER_SGD):
            state = powerSGD_hook.PowerSGDState(None, **self.comm_state_option)
        model.register_comm_hook(state=state, hook=hook)


@dataclass
class GradScalerKwargs(KwargsHandler):
    init_scale: float = 65536.0
    growth_factor: float = 2.0
    backoff_factor: float = 0.5
    growth_interval: int = 2000
    enabled: bool = True


@dataclass
class InitProcessGroupKwargs(KwargsHandler):
    backend: Optional[str] = "nccl"
    init_method: Optional[str] = None
    timeout: Optional[timedelta] = None

    def __post_init__(self):
        if self.timeout is None:
            self.timeout = timedelta(seconds=600 if self.backend == "nccl" else 1800)


FP8Format = Literal["HYBRID", "E4M3", "E5M2"]
AmaxComputeAlgorithm = Literal["max", "most_recent"]


@dataclass
class AORecipeKwargs(KwargsHandler):
    config: Optional["Float8LinearConfig"] = None
    module_filter_func: Optional[Callable] = None
    pad_inner_dim: Optional[bool] = None
    enable_fsdp_float8_all_gather: Optional[bool] = None

    def __post_init__(self):
        if not is_torchao_available():
            raise ImportError("TorchAO is not available. Please install it or use a different backend.")

        if self.config is None:
            from torchao.float8 import Float8LinearConfig

            if self.pad_inner_dim is None:
                self.pad_inner_dim = parse_flag_from_env("ACCELERATE_FP8_PAD_INNER_DIM", default=True)
            if self.enable_fsdp_float8_all_gather is None:
                self.enable_fsdp_float8_all_gather = parse_flag_from_env(
                    "ACCELERATE_FP8_ENABLE_FSDP_FLOAT8_ALL_GATHER", default=True
                )
            self.config = Float8LinearConfig(
                pad_inner_dim=self.pad_inner_dim,
                enable_fsdp_float8_all_gather=self.enable_fsdp_float8_all_gather,
            )


@dataclass
class TERecipeKwargs(KwargsHandler):
    use_autocast_during_eval: Optional[bool] = None
    margin: Optional[int] = None
    interval: Optional[int] = None
    fp8_format: FP8Format = None
    amax_history_len: Optional[int] = None
    amax_compute_algo: AmaxComputeAlgorithm = None
    override_linear_precision: tuple[bool, bool, bool] = None
    use_mxfp8_block_scaling: Optional[bool] = None

    def __post_init__(self):
        prefix = "ACCELERATE_FP8_"
        if not is_transformer_engine_available():
            raise ImportError("TransformerEngine is not available. Please install it or use a different backend.")
        if self.use_autocast_during_eval is None:
            self.use_autocast_during_eval = parse_flag_from_env(prefix + "USE_AUTOCAST_DURING_EVAL")
        if self.margin is None:
            self.margin = int(os.environ.get(prefix + "MARGIN", 0))
        if self.interval is None:
            self.interval = int(os.environ.get(prefix + "INTERVAL", 1))
        if self.fp8_format is None:
            self.fp8_format = os.environ.get(prefix + "FORMAT", "HYBRID")
        self.fp8_format = self.fp8_format.upper()
        if self.fp8_format not in get_args(FP8Format):
            raise ValueError(f"`fp8_format` must be one of {' or '.join(get_args(FP8Format))}.")
        if self.amax_compute_algo is None:
            self.amax_compute_algo = os.environ.get(prefix + "AMAX_COMPUTE_ALGO", "most_recent")
        self.amax_compute_algo = self.amax_compute_algo.lower()
        if self.amax_compute_algo not in get_args(AmaxComputeAlgorithm):
            raise ValueError(
                f"`amax_compute_algo` must be one of {' or '.join(get_args(AmaxComputeAlgorithm))}"
            )
        if self.amax_history_len is None:
            self.amax_history_len = int(os.environ.get(prefix + "AMAX_HISTORY_LEN", 1024))
        if self.override_linear_precision is None:
            self.override_linear_precision = tuple(
                parse_flag_from_env(prefix + name) for name in ("OVERRIDE_FPROP", "OVERRIDE_DGRAD", "OVERRIDE_WGRAD")
            )
        if self.use_mxfp8_block_scaling is None:
            self.use_mxfp8_block_scaling = parse_flag_from_env(prefix + "USE_MXFP8_BLOCK_SCALING")


ProfilerActivity = Literal["cpu", "xpu", "mtia", "cuda", "hpu"]


@dataclass
class ProfileKwargs(KwargsHandler):
    activities: Optional[list[ProfilerActivity]] = None
    schedule_option: Optional[dict[str, int]] = None
    on_trace_ready: Optional[Callable] = None
    record_shapes: bool = False
    profile_memory: bool = False
    with_stack: bool = False
    with_flops: bool = False
    with_modules: bool = False
    output_trace_dir: Optional[str] = None

    def _get_profiler_activity(self, activity: ProfilerActivity) -> torch.profiler.ProfilerActivity:
        kinds = torch.profiler.ProfilerActivity
        activities = {"cpu": kinds.CPU, "cuda": kinds.CUDA}
        if is_hpu_available():
            activities["hpu"] = kinds.HPU
        if torch.xpu.is_available():
            activities["xpu"] = kinds.XPU
        if torch.mtia.is_available():
            activities["mtia"] = kinds.MTIA

        if activity not in activities:
            raise ValueError(f"Invalid profiler activity: {activity}. Must be one of {list(activities)}.")
        return activities[activity]

    def build(self) -> torch.profiler.profile:
        activities = schedule = None
        if self.activities is not None:
            activities = [self._get_profiler_activity(activity) for activity in self.activities]
        if self.schedule_option is not None:
            schedule = torch.profiler.schedule(**self.schedule_option)

        return torch.profiler.profile(
            activities=activities,
            schedule=schedule,
            on_trace_ready=self.on_trace_ready,
            record_shapes=self.record_shapes,
            profile_memory=self.profile_memory,
            with_stack=self.with_stack,
            with_flops=self.with_flops,
            with_modules=self.with_modules,
        )


class DistributedType(str, enum.Enum):
    NO = "NO"
    MULTI_CPU = "MULTI_CPU"
    MULTI_GPU = "MULTI_GPU"
    MULTI_NPU = "MULTI_NPU"
    MULTI_MLU = "MULTI_MLU"
    MULTI_SDAA = "MULTI_SDAA"
    MULTI_MUSA = "MULTI_MUSA"
    MULTI_SUPA = "MULTI_SUPA"
    MULTI_XPU = "MULTI_XPU"
    DEEPSPEED = "DEEPSPEED"
    FSDP = "FSDP"
    XLA = "XLA"
    MEGATRON_LM = "MEGATRON_LM"
    MULTI_HPU = "MULTI_HPU"
    MULTI_NEURON = "MULTI_NEURON"


class SageMakerDistributedType(str, enum.Enum):
    NO = "NO"
    DATA_PARALLEL = "DATA_PARALLEL"
    MODEL_PARALLEL = "MODEL_PARALLEL"


class FP8BackendType(str, enum.Enum):
    NO = "NO"
    TE = "TE"
    AO = "AO"


class ComputeEnvironment(str, enum.Enum):
    LOCAL_MACHINE = "LOCAL_MACHINE"
    AMAZON_SAGEMAKER = "AMAZON_SAGEMAKER"


class DynamoBackend(str, BaseEnum):
    NO = "NO"
    EAGER = "EAGER"
    AOT_EAGER = "AOT_EAGER"
    INDUCTOR = "INDUCTOR"
    AOT_TS_NVFUSER = "AOT_TS_NVFUSER"
    NVPRIMS_NVFUSER = "NVPRIMS_NVFUSER"
    CUDAGRAPHS = "CUDAGRAPHS"
    OFI = "OFI"
    FX2TRT = "FX2TRT"
    ONNXRT = "ONNXRT"
    TENSORRT = "TENSORRT"
    AOT_TORCHXLA_TRACE_ONCE = "AOT_TORCHXLA_TRACE_ONCE"
    TORCHXLA_TRACE_ONCE = "TORCHXLA_TRACE_ONCE"
    TVM = "TVM"
    HPU_BACKEND = "HPU_BACKEND"
    NEURON = "NEURON"


class LoggerType(BaseEnum):
    ALL = "all"
    AIM = "aim"
    TENSORBOARD = "tensorboard"
    WANDB = "wandb"
    TRACKIO = "trackio"
    COMETML = "comet_ml"
    MLFLOW = "mlflow"
    CLEARML = "clearml"
    DVCLIVE = "dvclive"
    SWANLAB = "swanlab"


class PrecisionType(str, BaseEnum):
    NO = "no"
    FP8 = "fp8"
    FP16 = "fp16"
    BF16 = "bf16"


class RNGType(BaseEnum):
    TORCH = "torch"
    CUDA = "cuda"
    MLU = "mlu"
    SDAA = "sdaa"
    MUSA = "musa"
    NPU = "npu"
    XLA = "xla"
    XPU = "xpu"
    HPU = "hpu"
    NEURON = "neuron"
    GENERATOR = "generator"


class CustomDtype(enum.Enum):
    FP8 = "fp8"
    INT4 = "int4"
    INT2 = "int2"


@dataclass
class TensorInformation:
    shape: torch.Size
    dtype: torch.dtype


@dataclass
class DataLoaderConfiguration:
    split_batches: bool = False
    # None: dispatch only dataloaders over an `IterableDataset`
    dispatch_batches: bool = None
    even_batches: bool = True
    use_seedable_sampler: bool = False
    data_seed: int = None
    non_blocking: bool = False
    use_stateful_dataloader: bool = False


@dataclass
class ProjectConfiguration:
    project_dir: str = None
    logging_dir: str = None
    automatic_checkpoint_naming: bool = False
    total_limit: int = None
    iteration: int = 0
    save_on_each_node: bool = False

    def set_directories(self, project_dir: Optional[str] = None):
        self.project_dir = project_dir
        if self.logging_dir is None:
            self.logging_dir = project_dir

    def __post_init__(self):
        self.set_directories(self.project_dir)


@dataclass
class GradientAccumulationPlugin(KwargsHandler):
    num_steps: int = None
    adjust_scheduler: bool = True
    sync_with_dataloader: bool = True
    sync_each_batch: bool = False


@dataclass
class TorchDynamoPlugin(KwargsHandler):
    backend: DynamoBackend = None
    mode: str = None
    fullgraph: bool = None
    dynamic: bool = None
    options: Any = None
    disable: bool = False
    use_regional_compilation: bool = None

    def __post_init__(self):
        prefix = "ACCELERATE_DYNAMO_"
        if self.backend is None:
            self.backend = os.environ.get(prefix + "BACKEND", "no")
        self.backend = DynamoBackend(self.backend.upper())
        if self.mode is None:
            self.mode = os.environ.get(prefix + "MODE", "default")
        if self.fullgraph is None:
            self.fullgraph = _env_flag(prefix + "USE_FULLGRAPH")
        if self.use_regional_compilation is None:
            self.use_regional_compilation = _env_flag(prefix + "USE_REGIONAL_COMPILATION")
        if self.dynamic is None and prefix + "USE_DYNAMIC" in os.environ:
            self.dynamic = _env_flag(prefix + "USE_DYNAMIC")

    def to_dict(self):
        dynamo_config = copy.deepcopy(self.__dict__)
        dynamo_config["backend"] = dynamo_config["backend"].value.lower()
        return dynamo_config

    def to_kwargs(self):
        kwargs = super().to_kwargs()
        kwargs.pop("use_regional_compilation", None)
        return kwargs


# plugin attribute -> dotted key of the DeepSpeed config
_DS_PLUGIN_TO_CONFIG = {
    "gradient_accumulation_steps": "gradient_accumulation_steps",
    "gradient_clipping": "gradient_clipping",
    "zero_stage": "zero_optimization.stage",
    "offload_optimizer_device": "zero_optimization.offload_optimizer.device",
    "offload_param_device": "zero_optimization.offload_param.device",
    "offload_param_nvme_path": "zero_optimization.offload_param.nvme_path",
    "offload_optimizer_nvme_path": "zero_optimization.offload_optimizer.nvme_path",
    "zero3_save_16bit_model": "zero_optimization.stage3_gather_16bit_weights_on_model_save",
}


@dataclass
class DeepSpeedPlugin:
    # path, dict or `accelerate.utils.deepspeed.HfDeepSpeedConfig`
    hf_ds_config: Any = None
    gradient_accumulation_steps: int = None
    gradient_clipping: float = None
    zero_stage: int = None
    is_train_batch_min: bool = True
    offload_optimizer_device: str = None
    offload_param_device: str = None
    offload_optimizer_nvme_path: str = None
    offload_param_nvme_path: str = None
    zero3_init_flag: bool = None
    zero3_save_16bit_model: bool = None
    # comma-separated names of the MoE layer classes
    transformer_moe_cls_names: str = None

    def __post_init__(self):
        from .deepspeed import HfDeepSpeedConfig

        env = os.environ.get
        if self.gradient_accumulation_steps is None:
            gas = env("ACCELERATE_GRADIENT_ACCUMULATION_STEPS", "auto")
            self.gradient_accumulation_steps = int(gas) if gas.isdigit() else gas

        if self.gradient_clipping is None:
            clipping = env("ACCELERATE_GRADIENT_CLIPPING", "auto")
            self.gradient_clipping = clipping if clipping == "auto" else float(clipping)

        if self.zero_stage is None:
            self.zero_stage = int(env("ACCELERATE_DEEPSPEED_ZERO_STAGE", 2))

        for name in (
            "offload_optimizer_device",
            "offload_param_device",
            "offload_optimizer_nvme_path",
            "offload_param_nvme_path",
        ):
            if getattr(self, name) is None:
                setattr(self, name, env(f"ACCELERATE_DEEPSPEED_{name.upper()}", "none"))

        if self.zero3_save_16bit_model is None:
            self.zero3_save_16bit_model = _env_true("ACCELERATE_DEEPSPEED_ZERO3_SAVE_16BIT_MODEL", "false")

        if self.hf_ds_config is None:
            self.hf_ds_config = env("ACCELERATE_DEEPSPEED_CONFIG_FILE", "none")
        if isinstance(self.hf_ds_config, (dict, HfDeepSpeedConfig)) or (
            isinstance(self.hf_ds_config, str) and self.hf_ds_config != "none"
        ):
            if not isinstance(self.hf_ds_config, HfDeepSpeedConfig):
                self.hf_ds_config = HfDeepSpeedConfig(self.hf_ds_config)
            config = self.hf_ds_config.config
            config.setdefault("gradient_accumulation_steps", 1)
            if "zero_optimization" not in config:
                raise ValueError("Please specify the ZeRO optimization config in the DeepSpeed config.")

            self._deepspeed_config_checks()
            kwargs = {
                key: getattr(self, name)
                for name, key in _DS_PLUGIN_TO_CONFIG.items()
                if getattr(self, name) is not None
            }
            for key in kwargs:
                self.fill_match(key, **kwargs, must_match=False)
            self.hf_ds_config.set_stage_and_offload()

            # The values of the config file win over the ones the plugin was given.
            for name, key in _DS_PLUGIN_TO_CONFIG.items():
                value = self.hf_ds_config.get_value(key)
                if value is not None and value != "auto":
                    setattr(self, name, value)
        else:
            config = {
                "train_batch_size": "auto",
                "train_micro_batch_size_per_gpu": "auto",
                "gradient_accumulation_steps": self.gradient_accumulation_steps,
                "zero_optimization": {
                    "stage": self.zero_stage,
                    "offload_optimizer": {
                        "device": self.offload_optimizer_device,
                        "nvme_path": self.offload_optimizer_nvme_path
                        if self.offload_optimizer_device == "nvme"
                        else None,
                    },
                    "offload_param": {
                        "device": self.offload_param_device,
                        "nvme_path": self.offload_param_nvme_path if self.offload_param_device == "nvme" else None,
                    },
                    "stage3_gather_16bit_weights_on_model_save": self.zero3_save_16bit_model,
                },
            }
            if self.gradient_clipping is not None:
                config["gradient_clipping"] = self.gradient_clipping
            self.hf_ds_config = HfDeepSpeedConfig(config)

        self.deepspeed_config = self.hf_ds_config.config
        self.deepspeed_config["steps_per_print"] = float("inf")
        if self.zero3_init_flag is None:
            self.zero3_init_flag = _env_flag("ACCELERATE_DEEPSPEED_ZERO3_INIT", str(self.hf_ds_config.is_zero3()))
        if self.zero3_init_flag and not self.hf_ds_config.is_zero3():
            warnings.warn("DeepSpeed Zero3 Init flag is only applicable for ZeRO Stage 3. Setting it to False.")
            self.zero3_init_flag = False
        self._set_selected(False)

    def fill_match(self, ds_key_long, mismatches=None, must_match=True, **kwargs):
        # Replaces an "auto" value of the config by the kwarg of the same dotted key; with `must_match`,
        # records in `mismatches` a set config value that differs from its kwarg.
        mismatches = [] if mismatches is None else mismatches
        config, ds_key = self.hf_ds_config.find_config_node(ds_key_long)
        if config is None:
            return

        ds_val = config.get(ds_key)
        if ds_val == "auto":
            if ds_key_long not in kwargs:
                raise ValueError(
                    f"`{ds_key_long}` not found in kwargs. "
                    f"Please specify `{ds_key_long}` without `auto` (set to correct value) in the DeepSpeed config file or "
                    "pass it in kwargs."
                )
            config[ds_key] = kwargs[ds_key_long]
        elif must_match and ds_val is not None and ds_key_long in kwargs and ds_val != kwargs[ds_key_long]:
            mismatches.append(f"- ds {ds_key_long}={ds_val} vs arg {ds_key_long}={kwargs[ds_key_long]}")

    def is_auto(self, ds_key_long):
        return self.hf_ds_config.get_value(ds_key_long) == "auto"

    def get_value(self, ds_key_long, default=None):
        return self.hf_ds_config.get_value(ds_key_long, default)

    def deepspeed_config_process(self, prefix="", mismatches=None, config=None, must_match=True, **kwargs):
        mismatches = [] if mismatches is None else mismatches
        if config is None:
            config = self.deepspeed_config
        for key, value in config.items():
            if isinstance(value, dict):
                self.deepspeed_config_process(
                    prefix=prefix + key + ".", mismatches=mismatches, config=value, must_match=must_match, **kwargs
                )
            else:
                self.fill_match(prefix + key, mismatches, must_match=must_match, **kwargs)
        if mismatches and prefix == "":
            mismatches_msg = "\n".join(mismatches)
            raise ValueError(
                "Please correct the following DeepSpeed config values that mismatch kwargs "
                f" values:\n{mismatches_msg}\nThe easiest method is to set these DeepSpeed config values to 'auto'."
            )

    def set_mixed_precision(self, mixed_precision):
        ds_config = self.deepspeed_config
        use_bf16 = mixed_precision in ("bf16", "fp8")
        kwargs = {"fp16.enabled": mixed_precision == "fp16", "bf16.enabled": use_bf16}
        if mixed_precision == "fp16":
            ds_config.setdefault("fp16", {"enabled": True, "auto_cast": True})
        elif use_bf16:
            ds_config.setdefault("bf16", {"enabled": True})

        if mixed_precision != "no":
            diff_dtype = "bf16" if mixed_precision == "fp16" else "fp16"
            if str(ds_config.get(diff_dtype, {}).get("enabled", "False")).lower() == "true":
                raise ValueError(
                    f"`--mixed_precision` arg cannot be set to `{mixed_precision}` when `{diff_dtype}` is set in the DeepSpeed config file."
                )
        for dtype in ("fp16", "bf16"):
            ds_config.setdefault(dtype, {"enabled": False})
            self.fill_match(f"{dtype}.enabled", must_match=False, **kwargs)

        # On ROCm, bf16 gradients overflow in DeepSpeed's all-reduce unless they are communicated as fp32.
        if use_bf16 and is_rocm_available() and "communication_data_type" not in ds_config:
            ds_config["communication_data_type"] = "fp32"
            logger.info(
                "ROCm + DeepSpeed + bf16 detected: setting `communication_data_type='fp32'` to avoid bf16 "
                "overflow corrupting weights. Set it explicitly in your DeepSpeed config to override."
            )

    def set_deepspeed_weakref(self):
        # Registers a copy of the config with Transformers, which reads it when it builds a model.
        from .imports import is_transformers_available

        ds_config = copy.deepcopy(self.deepspeed_config)
        if self.zero3_init_flag and not is_transformers_available():
            raise Exception(
                "When `zero3_init_flag` is set, it requires Transformers to be installed. "
                "Please run `pip install transformers`."
            )
        for key in ("gradient_accumulation_steps", "train_micro_batch_size_per_gpu"):
            if ds_config.get(key, "auto") == "auto":
                ds_config[key] = 1
        if ds_config.get("train_batch_size") == "auto":
            del ds_config["train_batch_size"]

        if compare_versions("transformers", "<", "4.46"):
            from transformers.deepspeed import HfDeepSpeedConfig, unset_hf_deepspeed_config
        else:
            from transformers.integrations import HfDeepSpeedConfig, unset_hf_deepspeed_config

        unset_hf_deepspeed_config()
        self.dschf = HfDeepSpeedConfig(ds_config)

    def is_zero3_init_enabled(self):
        return self.zero3_init_flag

    @contextmanager
    def zero3_init_context_manager(self, enable=False):
        def set_flag(flag):
            self.zero3_init_flag = flag
            self.dschf = None
            self.set_deepspeed_weakref()

        old = self.zero3_init_flag
        if old == enable:
            yield
        else:
            set_flag(enable)
            yield
            set_flag(old)

    def _deepspeed_config_checks(self):
        ignored = [*_DS_PLUGIN_TO_CONFIG, "mixed_precision"]
        fields_from_accelerate_config = os.environ.get("ACCELERATE_CONFIG_DS_FIELDS", "").split(",")
        if any(name in ignored for name in fields_from_accelerate_config):
            raise ValueError(
                f"When using `deepspeed_config_file`, the following accelerate config variables will be ignored: {ignored}.\n"
                "Please specify them appropriately in the DeepSpeed config file.\n"
                "If you are using an accelerate config file, remove others config variables mentioned in the above specified list.\n"
                "The easiest method is to create a new config following the questionnaire via `accelerate config`.\n"
                "It will only ask for the necessary config variables when using `deepspeed_config_file`."
            )

    def set_moe_leaf_modules(self, model):
        if self.transformer_moe_cls_names is None:
            self.transformer_moe_cls_names = os.environ.get("ACCELERATE_DEEPSPEED_MOE_LAYER_CLS_NAMES", None)
        if self.transformer_moe_cls_names is None:
            return
        if compare_versions("deepspeed", "<", "0.14.0"):
            raise ImportError("DeepSpeed version must be >= 0.14.0 to use MOE support. Please update DeepSpeed.")
        from deepspeed.utils import set_z3_leaf_modules

        transformer_moe_cls = []
        for layer_class in self.transformer_moe_cls_names.split(","):
            transformer_cls = get_module_class_from_name(model, layer_class)
            if transformer_cls is None:
                raise Exception(
                    f"Could not find a transformer layer class called '{layer_class}' to wrap in the model."
                )
            transformer_moe_cls.append(transformer_cls)
        set_z3_leaf_modules(model, transformer_moe_cls)

    def select(self, _from_accelerator_state: bool = False):
        if not _from_accelerator_state:
            raise ValueError(
                "A `DeepSpeedPlugin` object must be enabled manually by calling `AcceleratorState().enable_deepspeed_plugin(plugin_key)`."
            )
        self.set_deepspeed_weakref()
        self._set_selected(True)

    def _unselect(self):
        self._set_selected(False)

    def _set_selected(self, value: bool):
        self._selected = value

    @property
    def selected(self):
        return self._selected

    @selected.setter
    def selected(self, value):
        raise NotImplementedError(
            "'enabled' can only be set through calling 'AcceleratorState().enable_deepspeed_plugin(key)'."
        )


def _enum_member(enum_cls, value: str, names: list[str]):
    # `value` is a member name in any case or the digits of a member value; `names[i]` has the value i + 1.
    if value.upper() in names:
        return enum_cls(names.index(value.upper()) + 1)
    if value.isdigit():
        return enum_cls(int(value))
    return enum_cls[value.upper()]


@dataclass
class FullyShardedDataParallelPlugin:
    fsdp_version: int = None
    # deprecated in favor of `reshard_after_forward`
    sharding_strategy: Union[str, "torch.distributed.fsdp.ShardingStrategy"] = None
    # a `bool` with FSDP2, else the name or the member of a `ShardingStrategy`
    reshard_after_forward: Union[str, "torch.distributed.fsdp.ShardingStrategy", bool] = None
    backward_prefetch: Optional[Union[str, "torch.distributed.fsdp.BackwardPrefetch"]] = None
    mixed_precision_policy: Optional[
        Union[dict, str, "torch.distributed.fsdp.MixedPrecision", "torch.distributed.fsdp.MixedPrecisionPolicy"]
    ] = None
    auto_wrap_policy: Optional[Union[Callable, Literal["transformer_based_wrap", "size_based_wrap", "no_wrap"]]] = None
    cpu_offload: Union[bool, "torch.distributed.fsdp.CPUOffload", "torch.distributed.fsdp.CPUOffloadPolicy"] = None
    ignored_modules: Optional[Union[Iterable[torch.nn.Module], str]] = None
    state_dict_type: Union[str, "torch.distributed.fsdp.StateDictType"] = None
    state_dict_config: Optional[
        Union["torch.distributed.fsdp.FullStateDictConfig", "torch.distributed.fsdp.ShardedStateDictConfig"]
    ] = None
    optim_state_dict_config: Optional[
        Union["torch.distributed.fsdp.FullOptimStateDictConfig", "torch.distributed.fsdp.ShardedOptimStateDictConfig"]
    ] = None
    limit_all_gathers: bool = True
    use_orig_params: Optional[bool] = None
    param_init_fn: Optional[Callable[[torch.nn.Module], None]] = None
    sync_module_states: Optional[bool] = None
    forward_prefetch: bool = None
    activation_checkpointing: bool = None
    activation_checkpointing_offload: bool = None
    cpu_ram_efficient_loading: bool = None
    transformer_cls_names_to_wrap: Optional[list[str]] = None
    min_num_params: Optional[int] = None

    def __post_init__(self):
        from torch.distributed.fsdp import BackwardPrefetch, ShardingStrategy

        fsdp2_warnings = []
        env = os.environ.get

        if self.fsdp_version is None:
            self.fsdp_version = int(env("FSDP_VERSION", "1"))
        is_v1, is_v2 = self.fsdp_version == 1, self.fsdp_version == 2

        if self.sharding_strategy is not None:
            fsdp2_warnings.append(
                "sharding_strategy is deprecated in favor of reshard_after_forward. "
                "This will be removed in a future version of Accelerate."
            )
        if is_v1:
            if self.sharding_strategy is None:
                self.sharding_strategy = env("FSDP_SHARDING_STRATEGY", "FULL_SHARD")
            if isinstance(self.sharding_strategy, str):
                self.sharding_strategy = _enum_member(ShardingStrategy, self.sharding_strategy, FSDP_SHARDING_STRATEGY)

        if self.reshard_after_forward is None and self.sharding_strategy is None:
            self.reshard_after_forward = env("FSDP_RESHARD_AFTER_FORWARD", "true" if is_v2 else "FULL_SHARD")
        if isinstance(self.reshard_after_forward, str):
            if is_v2:
                self.reshard_after_forward = str_to_bool(self.reshard_after_forward.lower(), to_bool=True)
            else:
                self.reshard_after_forward = _enum_member(
                    ShardingStrategy, self.reshard_after_forward, FSDP_SHARDING_STRATEGY
                )

        if is_v2 and not isinstance(self.reshard_after_forward, bool):
            raise ValueError(
                f"reshard_after_forward set to {self.reshard_after_forward}. This is not supported with FSDP2, please set to a `bool`"
            )
        if is_v1 and isinstance(self.reshard_after_forward, bool):
            raise ValueError(
                f"reshard_after_forward set to {self.reshard_after_forward}. This is not supported with FSDP1, please set to a `str` or an instance of `torch.distributed.fsdp.fully_sharded_data_parallel.ShardingStrategy`"
            )

        if self.cpu_offload is None:
            self.cpu_offload = _env_flag("FSDP_OFFLOAD_PARAMS")
        self.set_cpu_offload()
        self.validate_cpu_offload()

        prefetch = self.backward_prefetch
        if prefetch is None:
            prefetch = env("FSDP_BACKWARD_PREFETCH", None)
        if isinstance(prefetch, str) and prefetch.upper() == "NO_PREFETCH":
            prefetch = None
        if prefetch is not None and not isinstance(prefetch, BackwardPrefetch):
            if isinstance(prefetch, int):
                prefetch = BackwardPrefetch(prefetch)
            else:
                prefetch = _enum_member(BackwardPrefetch, prefetch, FSDP_BACKWARD_PREFETCH)
        if is_v2 and prefetch is not None:
            fsdp2_warnings.append("backward_prefetch is not supported in FSDP2. Setting backward prefetch to None.")
            prefetch = None
        self.backward_prefetch = prefetch

        self.set_state_dict_type()

        if self.auto_wrap_policy is None:
            self.auto_wrap_policy = env("FSDP_AUTO_WRAP_POLICY", "NO_WRAP")
        if isinstance(self.auto_wrap_policy, str):
            policy = self.auto_wrap_policy.upper()
            if policy not in FSDP_AUTO_WRAP_POLICY:
                raise ValueError(
                    f"Invalid auto wrap policy: {self.auto_wrap_policy}. Must be one of {FSDP_AUTO_WRAP_POLICY}"
                )
            from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy, transformer_auto_wrap_policy

            if policy == "TRANSFORMER_BASED_WRAP":
                self.auto_wrap_policy = transformer_auto_wrap_policy
                if self.transformer_cls_names_to_wrap is None:
                    self.transformer_cls_names_to_wrap = env("FSDP_TRANSFORMER_CLS_TO_WRAP", None)
                if isinstance(self.transformer_cls_names_to_wrap, str):
                    self.transformer_cls_names_to_wrap = self.transformer_cls_names_to_wrap.split(",")
            elif policy == "SIZE_BASED_WRAP":
                self.auto_wrap_policy = size_based_auto_wrap_policy
                if self.min_num_params is None:
                    self.min_num_params = int(env("FSDP_MIN_NUM_PARAMS", 0))
                elif not isinstance(self.min_num_params, int):
                    raise ValueError(
                        f"`min_num_params` must be an integer. Got {self.min_num_params} of type {type(self.min_num_params)}"
                    )
            else:
                self.auto_wrap_policy = None

        if self.use_orig_params is None and is_v1:
            self.use_orig_params = _env_flag("FSDP_USE_ORIG_PARAMS")
        if is_v2 and self.use_orig_params is not None:
            fsdp2_warnings.append("use_orig_params is obsolete in FSDP2, as FSDP2 always uses the original parameters.")
            self.use_orig_params = None

        if self.sync_module_states is None and is_v1:
            self.sync_module_states = _env_flag("FSDP_SYNC_MODULE_STATES")
        if is_v2 and self.sync_module_states is not None:
            fsdp2_warnings.append(
                "sync_module_states is obsolete in FSDP2, as it is not needed anymore."
                "Setting sync_module_states to None."
            )
            self.sync_module_states = None

        if self.forward_prefetch is None and is_v1:
            self.forward_prefetch = _env_flag("FSDP_FORWARD_PREFETCH")
        if is_v2 and self.forward_prefetch is not None:
            raise ValueError("forward_prefetch is not yet implemented in FSDP2, set to None or use `fsdp_version=1`")

        if self.activation_checkpointing is None:
            self.activation_checkpointing = _env_flag("FSDP_ACTIVATION_CHECKPOINTING")
        if self.activation_checkpointing_offload is None:
            self.activation_checkpointing_offload = _env_flag("FSDP_ACTIVATION_CHECKPOINTING_OFFLOAD")
        if self.activation_checkpointing_offload and not self.activation_checkpointing:
            raise ValueError("`activation_checkpointing_offload=True` requires `activation_checkpointing=True`.")
        if self.activation_checkpointing_offload and not is_v2:
            raise ValueError("`activation_checkpointing_offload=True` requires `fsdp_version=2`.")

        if self.ignored_modules is None:
            self.ignored_modules = env("FSDP_IGNORED_MODULES", None)

        if self.cpu_ram_efficient_loading is None:
            self.cpu_ram_efficient_loading = _env_flag("FSDP_CPU_RAM_EFFICIENT_LOADING")
        else:
            # read back by the code that loads the checkpoint
            os.environ["FSDP_CPU_RAM_EFFICIENT_LOADING"] = str(self.cpu_ram_efficient_loading)

        if is_v1 and self.cpu_ram_efficient_loading and not self.sync_module_states:
            warnings.warn(
                "sync_module_states cannot be False since efficient cpu ram loading enabled. "
                "Setting sync_module_states to True."
            )
            self.sync_module_states = True

        if isinstance(self.mixed_precision_policy, str):
            self.set_mixed_precision(self.mixed_precision_policy, override=True)
        elif isinstance(self.mixed_precision_policy, dict):
            self.set_mixed_precision(self.mixed_precision_policy)
        if self.mixed_precision_policy is not None:
            self.validate_mixed_precision_policy()

        if self.sync_module_states:
            device_type = get_torch_accelerator_backend()[0] or "cpu"
            if device_type in ("cpu", "mps"):
                raise RuntimeError(
                    f"FSDP parameter initialization with `sync_module_states=True` is not supported on {device_type}."
                )
            device = torch.device(device_type)
            self.param_init_fn = lambda x: x.to_empty(device=device, recurse=False)

        if is_torch_version("<", "2.7.0") and is_v2 and self.ignored_modules is not None:
            fsdp2_warnings.append(
                "FSDP2 ignored_params/ignored_modules is not available for torch version < 2.7.0"
                "Setting ignored_modules to None."
            )
            self.ignored_modules = None

        if fsdp2_warnings:
            logger.warning("Multiple deprecation warnings due to FSDP2 conversion:\n".join(fsdp2_warnings))

    def set_state_dict_type(self, state_dict_type=None):
        from torch.distributed.fsdp.fully_sharded_data_parallel import (
            FullOptimStateDictConfig,
            FullStateDictConfig,
            ShardedOptimStateDictConfig,
            ShardedStateDictConfig,
            StateDictType,
        )

        if state_dict_type is not None:
            self.state_dict_type = state_dict_type
        if self.state_dict_type is None:
            self.state_dict_type = os.environ.get(
                "FSDP_STATE_DICT_TYPE", "FULL_STATE_DICT" if self.fsdp_version == 1 else "SHARDED_STATE_DICT"
            )
        if isinstance(self.state_dict_type, str):
            if self.state_dict_type.isdigit():
                self.state_dict_type = StateDictType(int(self.state_dict_type))
            else:
                self.state_dict_type = StateDictType[self.state_dict_type.upper()]

        configs = {
            StateDictType.FULL_STATE_DICT: (FullStateDictConfig, FullOptimStateDictConfig, {"rank0_only": True}),
            StateDictType.SHARDED_STATE_DICT: (ShardedStateDictConfig, ShardedOptimStateDictConfig, {}),
        }.get(self.state_dict_type)
        if configs:
            model_config, optim_config, kwargs = configs
            if self.state_dict_config is None:
                self.state_dict_config = model_config(offload_to_cpu=True, **kwargs)
            if self.optim_state_dict_config is None:
                self.optim_state_dict_config = optim_config(offload_to_cpu=True, **kwargs)

        if self.fsdp_version == 2 and self.state_dict_type == StateDictType.LOCAL_STATE_DICT:
            raise ValueError(
                "FSDP2 does not support LOCAL_STATE_DICT. "
                "Please set `fsdp_state_dict_type` to `SHARDED_STATE_DICT` or `FULL_STATE_DICT`."
            )

    def set_auto_wrap_policy(self, model):
        # Binds the policy to the classes or the size it wraps; the default classes are the model's `_no_split_modules`.
        from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy, transformer_auto_wrap_policy

        if self.auto_wrap_policy == transformer_auto_wrap_policy:
            if self.transformer_cls_names_to_wrap is None:
                self.transformer_cls_names_to_wrap = [
                    name
                    for name in getattr(model, "_no_split_modules", None) or []
                    if get_module_class_from_name(model, name) is not None
                ]
            transformer_cls_to_wrap = set()
            for layer_class in self.transformer_cls_names_to_wrap:
                transformer_cls = get_module_class_from_name(model, layer_class)
                if transformer_cls is None:
                    raise ValueError(f"Could not find the transformer layer class {layer_class} in the model.")
                transformer_cls_to_wrap.add(transformer_cls)

            self.auto_wrap_policy = functools.partial(
                self.auto_wrap_policy, transformer_layer_cls=transformer_cls_to_wrap
            )
        elif self.auto_wrap_policy == size_based_auto_wrap_policy:
            if self.min_num_params > 0:
                self.auto_wrap_policy = functools.partial(self.auto_wrap_policy, min_num_params=self.min_num_params)
            else:
                self.auto_wrap_policy = None

    def _mixed_precision_class(self):
        from torch.distributed import fsdp

        return fsdp.MixedPrecisionPolicy if self.fsdp_version == 2 else fsdp.MixedPrecision

    def set_mixed_precision(self, mixed_precision, buffer_autocast=False, override=False):
        # `mixed_precision` is "fp8", "fp16", "bf16", "fp32" or a dtype; a policy that is already set is kept
        # unless `override`, and one given as a dict is converted.
        dtypes = {**_DTYPES, "fp8": torch.bfloat16}
        valid_dtypes = [torch.bfloat16, torch.float16, torch.bfloat16, torch.float32]

        dtype = mixed_precision
        if isinstance(mixed_precision, str):
            dtype = dtypes.get(mixed_precision)
            if dtype is None:
                raise ValueError(
                    f"Invalid mixed precision: {mixed_precision}. Must be one of {['fp8', 'fp16', 'bf16', 'fp32']}"
                )
        elif isinstance(mixed_precision, torch.dtype) and mixed_precision not in valid_dtypes:
            raise ValueError(f"Invalid mixed precision: {mixed_precision}. Must be one of {valid_dtypes}")

        has_buffer_dtype = self.fsdp_version == 1
        policy_cls = self._mixed_precision_class()

        if override or self.mixed_precision_policy is None:
            dtype_args = {"param_dtype": dtype, "reduce_dtype": dtype}
            if has_buffer_dtype:
                dtype_args["buffer_dtype"] = torch.float32 if buffer_autocast else dtype
            self.mixed_precision_policy = policy_cls(**dtype_args)
        elif isinstance(self.mixed_precision_policy, dict):
            valid_keys = ["param_dtype", "reduce_dtype"] + (["buffer_dtype"] if has_buffer_dtype else [])
            policy = self.mixed_precision_policy
            if any(k not in policy for k in valid_keys) or any(v not in valid_dtypes for v in policy.values()):
                raise ValueError(
                    f"Invalid mixed precision policy: {policy}. "
                    f"Must be a `dict` with keys {valid_keys}."
                    f"Values must be one of {valid_dtypes}"
                )
            self.mixed_precision_policy = policy_cls(**policy)

    def validate_mixed_precision_policy(self):
        policy_cls = self._mixed_precision_class()
        if not isinstance(self.mixed_precision_policy, policy_cls):
            raise ValueError(
                f"mixed_precision_policy must be an instance of `torch.distributed.fsdp.{policy_cls.__name__}`."
            )

    def set_cpu_offload(self):
        from torch.distributed import fsdp

        if isinstance(self.cpu_offload, bool):
            if self.fsdp_version == 2:
                self.cpu_offload = fsdp.CPUOffloadPolicy() if self.cpu_offload else fsdp.OffloadPolicy()
            else:
                self.cpu_offload = fsdp.CPUOffload(offload_params=self.cpu_offload)

    def validate_cpu_offload(self):
        from torch.distributed import fsdp

        if self.fsdp_version == 2 and not isinstance(self.cpu_offload, fsdp.OffloadPolicy):
            raise ValueError(
                f"`cpu_offload` must be an instance of `torch.distributed.fsdp.OffloadPolicy` in FSDP2, got {self.cpu_offload}"
            )
        if self.fsdp_version == 1 and not isinstance(self.cpu_offload, fsdp.CPUOffload):
            raise ValueError(
                f"`cpu_offload` must be an instance of `torch.distributed.fsdp.CPUOffload` in FSDP1, got {self.cpu_offload}"
            )


@dataclass
class TorchTensorParallelPlugin:
    tp_size: int = 1
    torch_device_mesh: Optional["torch.distributed.DeviceMesh"] = None


@dataclass
class TorchContextParallelConfig:
    cp_comm_strategy: Optional[str] = None

    def __post_init__(self):
        if self.cp_comm_strategy is None:
            self.cp_comm_strategy = os.environ.get("PARALLELISM_CONFIG_CP_COMM_STRATEGY", "allgather")
        if self.cp_comm_strategy not in ["allgather", "alltoall"]:
            raise ValueError(
                f"Invalid cp_comm_strategy: {self.cp_comm_strategy}. Must be one of 'allgather' or 'alltoall'."
            )


@dataclass
class DeepSpeedSequenceParallelConfig:
    # must be given (here or in the environment) unless the length may vary between batches
    sp_seq_length: Optional[int] = None
    sp_seq_length_is_variable: Optional[bool] = None
    # 'flash_attention_2', 'flash_attention_3', 'sdpa' or a flash attention kernel of the Hub
    sp_attn_implementation: Optional[str] = None
    sp_allow_recurrent_layers: Optional[bool] = None
    sp_disable_in_eval: Optional[bool] = None

    def __post_init__(self):
        prefix = "PARALLELISM_CONFIG_SP_"
        if self.sp_seq_length_is_variable is None:
            self.sp_seq_length_is_variable = _env_true(prefix + "SEQ_LENGTH_IS_VARIABLE", "true")

        if not self.sp_seq_length_is_variable and self.sp_seq_length is None:
            if prefix + "SEQ_LENGTH" not in os.environ:
                raise ValueError(
                    "when `sp_seq_length_is_variable` is `False` `sp_seq_length` must be provided either through the constructor or the environment variable PARALLELISM_CONFIG_SP_SEQ_LENGTH"
                )
            seq_length = os.environ[prefix + "SEQ_LENGTH"]
            self.sp_seq_length = None if seq_length == "None" else int(seq_length)

        if self.sp_attn_implementation is None:
            self.sp_attn_implementation = os.environ.get(prefix + "ATTN_IMPLEMENTATION", None)
        if self.sp_allow_recurrent_layers is None:
            self.sp_allow_recurrent_layers = _env_true(prefix + "ALLOW_RECURRENT_LAYERS", "false")
        if self.sp_disable_in_eval is None:
            self.sp_disable_in_eval = _env_true(prefix + "DISABLE_IN_EVAL", "true")

        attn = self.sp_attn_implementation
        builtin = ["flash_attention_2", "flash_attention_3", "sdpa"]
        if attn in ("eager", "flex_attention"):
            raise ValueError(
                f"Invalid sp_attn_implementation: {attn}. "
                "'eager' and 'flex_attention' are not supported with sequence parallelism."
            )
        if attn is not None and attn not in builtin and ("/" not in attn or "flash-attn" not in attn):
            raise ValueError(
                f"Invalid sp_attn_implementation: {attn}. "
                f"Must be one of {builtin} or a hub-hosted flash attention kernel "
                "(e.g. 'kernels-community/flash-attn2')."
            )


@dataclass
class TorchTensorParallelConfig:
    enable_async_tp: bool = False

    def __post_init__(self):
        if not compare_versions("transformers", ">=", BETA_TP_AVAILABLE_TRANSFORMERS_VERSION):
            raise ValueError(f"TP requires transformers >= {BETA_TP_AVAILABLE_TRANSFORMERS_VERSION}")
        if self.enable_async_tp:
            warnings.warn("Async tensor parallelism is currently not supported, ignoring this option.")


def _optional_int(value):
    return None if value is None else int(value)


# (attribute, converter of the environment value, default); the variable is MEGATRON_LM_<ATTRIBUTE>
_MEGATRON_ENV_DEFAULTS = (
    ("tp_degree", int, 1),
    ("pp_degree", int, 1),
    ("use_custom_fsdp", str_to_bool, "False"),
    ("no_load_optim", str_to_bool, "False"),
    ("eod_mask_loss", str_to_bool, "False"),
    ("no_save_optim", str_to_bool, "False"),
    ("optimizer_cpu_offload", str_to_bool, "False"),
    ("overlap_cpu_optimizer_d2h_h2d", str_to_bool, "False"),
    ("use_precision_aware_optimizer", str_to_bool, "False"),
    ("decoder_last_pipeline_num_layers", _optional_int, None),
    ("num_micro_batches", int, 1),
    ("gradient_clipping", float, 1.0),
    ("recompute_activations", str_to_bool, "False"),
    ("use_distributed_optimizer", str_to_bool, "False"),
    ("sequence_parallelism", str_to_bool, "False"),
    ("recompute_granularity", str, "full"),
    ("recompute_method", str, "uniform"),
    ("recompute_num_layers", int, 1),
    ("attention_backend", str_to_bool, "True"),
    ("expert_model_parallel_size", int, 1),
    ("context_parallel_size", int, 2),
    ("attention_dropout", float, "0.0"),
    ("hidden_dropout", float, "0.0"),
    ("attention_softmax_in_fp32", str_to_bool, "True"),
    ("expert_tensor_parallel_size", int, 1),
    ("calculate_per_token_loss", str_to_bool, "True"),
    ("use_rotary_position_embeddings", str_to_bool, "True"),
)

# plugin attributes passed to Megatron-LM, in order, and the Megatron name of those that have another one
_MEGATRON_ARG_ATTRS = (
    "tp_degree pp_degree pipeline_model_parallel_split_rank num_layers_per_virtual_pipeline_stage DDP_impl "
    "use_distributed_optimizer sequence_parallelism gradient_clipping num_micro_batches consumed_samples "
    "no_wd_decay_cond scale_lr_cond lr_mult megatron_dataset_flag eval_iters eval_interval use_custom_fsdp "
    "no_load_optim eod_mask_loss no_save_optim optimizer_cpu_offload overlap_cpu_optimizer_d2h_h2d "
    "use_precision_aware_optimizer decoder_last_pipeline_num_layers recompute_granularity recompute_method "
    "recompute_num_layers attention_backend expert_model_parallel_size context_parallel_size attention_dropout "
    "hidden_dropout attention_softmax_in_fp32 expert_tensor_parallel_size calculate_per_token_loss "
    "use_rotary_position_embeddings"
).split()
_MEGATRON_ARG_NAMES = {
    "tp_degree": "tensor_model_parallel_size",
    "pp_degree": "pipeline_model_parallel_size",
    "sequence_parallelism": "sequence_parallel",
    "gradient_clipping": "clip_grad",
}


@dataclass
class MegatronLMPlugin:
    tp_degree: int = None
    pp_degree: int = None
    use_custom_fsdp: bool = None
    overlap_cpu_optimizer_d2h_h2d: bool = None
    no_load_optim: bool = None
    eod_mask_loss: bool = None
    no_save_optim: bool = None
    optimizer_cpu_offload: bool = None
    use_precision_aware_optimizer: bool = None
    decoder_last_pipeline_num_layers: int = None
    recompute_granularity: str = None
    recompute_method: str = None
    recompute_num_layers: int = None
    attention_backend: bool = None
    expert_model_parallel_size: int = None
    context_parallel_size: int = None
    attention_dropout: float = None
    hidden_dropout: float = None
    attention_softmax_in_fp32: bool = None
    expert_tensor_parallel_size: int = None
    calculate_per_token_loss: bool = None
    use_rotary_position_embeddings: bool = None
    num_micro_batches: int = None
    gradient_clipping: float = None
    sequence_parallelism: bool = None
    recompute_activations: bool = None
    use_distributed_optimizer: bool = None
    pipeline_model_parallel_split_rank: int = None
    num_layers_per_virtual_pipeline_stage: int = None
    is_train_batch_min: str = True
    train_iters: int = None
    train_samples: int = None
    weight_decay_incr_style: str = "constant"
    start_weight_decay: float = None
    end_weight_decay: float = None
    lr_decay_style: str = "linear"
    lr_decay_iters: int = None
    lr_decay_samples: int = None
    lr_warmup_iters: int = None
    lr_warmup_samples: int = None
    lr_warmup_fraction: float = None
    min_lr: float = 0
    # [train, valid, test]
    consumed_samples: list[int] = None
    no_wd_decay_cond: Optional[Callable] = None
    scale_lr_cond: Optional[Callable] = None
    lr_mult: float = 1.0
    megatron_dataset_flag: bool = False
    seq_length: int = None
    encoder_seq_length: int = None
    decoder_seq_length: int = None
    tensorboard_dir: str = None
    set_all_logging_options: bool = False
    eval_iters: int = 100
    eval_interval: int = 1000
    return_logits: bool = False
    custom_train_step_class: Optional[Any] = None
    custom_train_step_kwargs: Optional[dict[str, Any]] = None
    custom_model_provider_function: Optional[Callable] = None
    custom_prepare_model_function: Optional[Callable] = None
    custom_megatron_datasets_provider_function: Optional[Callable] = None
    custom_get_batch_function: Optional[Callable] = None
    custom_loss_function: Optional[Callable] = None
    other_megatron_args: Optional[dict[str, Any]] = None

    def __post_init__(self):
        for name, convert, default in _MEGATRON_ENV_DEFAULTS:
            if getattr(self, name) is None:
                value = convert(os.environ.get(f"MEGATRON_LM_{name.upper()}", default))
                setattr(self, name, value == 1 if convert is str_to_bool else value)

        self.DDP_impl = "local" if self.pp_degree > 1 or self.use_distributed_optimizer else "torch"

        if self.consumed_samples is not None and len(self.consumed_samples) in (1, 2):
            self.consumed_samples.extend([0] * (3 - len(self.consumed_samples)))

        self.megatron_lm_default_args = {
            _MEGATRON_ARG_NAMES.get(name, name): getattr(self, name) for name in _MEGATRON_ARG_ATTRS
        }
        if self.tensorboard_dir is not None:
            self.megatron_lm_default_args["tensorboard_dir"] = self.tensorboard_dir
            if self.set_all_logging_options:
                self.set_tensorboard_logging_options()
        if self.other_megatron_args is not None:
            self.megatron_lm_default_args.update(self.other_megatron_args)

    def set_network_size_args(self, model, batch_data=None):
        model_config_type = model.config.model_type.lower()
        for model_type, parser in MODEL_CONFIGS_TO_MEGATRON_PARSERS.items():
            if model_type in model_config_type:
                parser(self, model, batch_data)
                return
        raise ValueError(
            f"Accelerate Megatron-LM integration not supports {model_config_type} model. "
            "You can add your own model config parser."
        )

    def set_mixed_precision(self, mixed_precision):
        if mixed_precision == "fp16":
            self.megatron_lm_default_args["fp16"] = True
        elif mixed_precision == "bf16":
            self.megatron_lm_default_args["bf16"] = True
            self.DDP_impl = "local"
            self.megatron_lm_default_args["DDP_impl"] = self.DDP_impl

    def set_training_args(self, micro_batch_size, dp_degree):
        self.data_parallel_size = dp_degree
        self.micro_batch_size = micro_batch_size
        self.global_batch_size = dp_degree * micro_batch_size * self.num_micro_batches
        self.megatron_lm_default_args.update(
            data_parallel_size=self.data_parallel_size,
            micro_batch_size=self.micro_batch_size,
            global_batch_size=self.global_batch_size,
        )

    def set_optimizer_type(self, optimizer):
        optimizer_name = optimizer.__class__.__name__.lower()
        args, defaults = self.megatron_lm_default_args, optimizer.defaults
        if "adam" in optimizer_name:
            args["optimizer"] = "adam"
            args["adam_beta1"], args["adam_beta2"] = defaults["betas"][0], defaults["betas"][1]
            args["adam_eps"] = defaults["eps"]
        elif "sgd" in optimizer_name:
            args["optimizer"] = "sgd"
            args["sgd_momentum"] = defaults["momentum"]
        else:
            raise ValueError(f"Optimizer {optimizer_name} is not supported by Megatron-LM")

        args["lr"] = defaults["lr"]
        args["weight_decay"] = defaults["weight_decay"]

    def set_scheduler_args(self, scheduler):
        args = self.megatron_lm_default_args
        if self.train_iters is None:
            self.train_iters = scheduler.total_num_steps // args["data_parallel_size"]
            if self.train_samples is not None:
                self.train_samples = None
                warnings.warn(
                    "Ignoring `train_samples` as `train_iters` based on scheduler is being used for training."
                )
        if self.lr_warmup_iters is None:
            self.lr_warmup_iters = scheduler.warmup_num_steps // args["data_parallel_size"]
            if self.lr_warmup_samples is not None:
                warnings.warn(
                    "Ignoring `lr_warmup_samples` as `lr_warmup_iters` based on scheduler is being used for training."
                )
            self.lr_warmup_samples = 0

        for name in (
            "train_iters",
            "lr_warmup_iters",
            "train_samples",
            "lr_warmup_samples",
            "lr_decay_iters",
            "lr_decay_samples",
            "lr_warmup_fraction",
            "lr_decay_style",
            "weight_decay_incr_style",
            "start_weight_decay",
            "end_weight_decay",
            "min_lr",
        ):
            args[name] = getattr(self, name)

    def set_tensorboard_logging_options(self):
        from megatron.training.arguments import _add_logging_args

        parser = _add_logging_args(argparse.ArgumentParser())
        self.dataset_args = vars(parser.parse_known_args()[0])
        for key in self.dataset_args:
            if key.startswith("log_"):
                self.megatron_lm_default_args[key] = True
            elif key.startswith("no_log_"):
                self.megatron_lm_default_args[key.replace("no_", "")] = True


MODEL_CONFIGS_TO_MEGATRON_PARSERS = {}


def add_model_config_to_megatron_parser(model_type: str):
    # Registers `func(plugin, model, batch_data)` for the models whose config `model_type` contains this name.
    def register(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)

        MODEL_CONFIGS_TO_MEGATRON_PARSERS[model_type] = func
        return wrapper

    return register


def _batch_or_max_length(batch_data, key, max_position_embeddings):
    return max_position_embeddings if batch_data is None else batch_data[key].shape[1]


@add_model_config_to_megatron_parser("megatron-bert")
def parse_bert_config(megatron_lm_plugin, model, batch_data):
    plugin, config = megatron_lm_plugin, model.config
    if plugin.seq_length is not None:
        if plugin.encoder_seq_length is not None:
            warnings.warn("Both `seq_length` and `encoder_seq_length` are set. Using `encoder_seq_length`.")
        plugin.seq_length = plugin.encoder_seq_length
    elif plugin.encoder_seq_length is not None:
        plugin.seq_length = plugin.encoder_seq_length
    else:
        plugin.seq_length = _batch_or_max_length(batch_data, "input_ids", config.max_position_embeddings)
    plugin.megatron_lm_default_args.update(
        seq_length=plugin.seq_length,
        model_type_name="bert",
        num_layers=config.num_hidden_layers,
        hidden_size=config.hidden_size,
        num_attention_heads=config.num_attention_heads,
        max_position_embeddings=config.max_position_embeddings,
        pretraining_flag="maskedlm" in model.__class__.__name__.lower(),
        orig_vocab_size=config.vocab_size,
        model_return_dict=config.return_dict,
        num_labels=config.num_labels,
    )


@add_model_config_to_megatron_parser("gpt2")
def parse_gpt2_config(megatron_lm_plugin, model, batch_data):
    plugin, config = megatron_lm_plugin, model.config
    if plugin.seq_length is not None:
        if plugin.decoder_seq_length is not None:
            warnings.warn("Both `seq_length` and `decoder_seq_length` are set. Using `decoder_seq_length`.")
        plugin.seq_length = plugin.decoder_seq_length
    elif plugin.decoder_seq_length is not None:
        plugin.seq_length = plugin.decoder_seq_length
    else:
        plugin.seq_length = _batch_or_max_length(batch_data, "input_ids", config.n_positions)
    plugin.megatron_lm_default_args.update(
        seq_length=plugin.seq_length,
        return_logits=plugin.return_logits,
        tokenizer_type="GPT2BPETokenizer",
        model_type_name="gpt",
        num_layers=config.n_layer,
        hidden_size=config.n_embd,
        num_attention_heads=config.n_head,
        max_position_embeddings=config.n_positions,
        pretraining_flag=True,
        orig_vocab_size=config.vocab_size,
        model_return_dict=config.return_dict,
    )


@add_model_config_to_megatron_parser("t5")
def parse_t5_config(megatron_lm_plugin, model, batch_data):
    plugin, config = megatron_lm_plugin, model.config
    max_position_embeddings = config.n_positions if hasattr(config, "n_positions") else 1024
    if plugin.encoder_seq_length is None:
        plugin.encoder_seq_length = _batch_or_max_length(batch_data, "input_ids", max_position_embeddings)
    if plugin.decoder_seq_length is None:
        plugin.decoder_seq_length = _batch_or_max_length(batch_data, "labels", max_position_embeddings)
    plugin.megatron_lm_default_args.update(
        encoder_seq_length=plugin.encoder_seq_length,
        decoder_seq_length=plugin.decoder_seq_length,
        model_type_name="t5",
        num_layers=config.num_layers,
        hidden_size=config.d_model,
        num_attention_heads=config.num_heads,
        max_position_embeddings=max_position_embeddings,
        pretraining_flag=True,
        orig_vocab_size=config.vocab_size,
        model_return_dict=config.return_dict,
    )


def _parse_decoder_config(plugin, model, batch_data, tokenizer_type, pretraining_flag):
    # the arguments that the llama and the GLM4 MoE parsers have in common
    config = model.config
    if plugin.seq_length is None:
        plugin.seq_length = getattr(config, "max_sequence_length", None)
        if plugin.seq_length is None:
            if plugin.decoder_seq_length is not None:
                plugin.seq_length = plugin.decoder_seq_length
            else:
                plugin.seq_length = _batch_or_max_length(batch_data, "input_ids", config.max_position_embeddings)
    plugin.megatron_lm_default_args.update(
        return_logits=plugin.return_logits,
        tokenizer_type=tokenizer_type,
        model_type_name="gpt",
        num_layers=config.num_hidden_layers,
        pretraining_flag=pretraining_flag,
        hidden_size=config.hidden_size,
        num_attention_heads=config.num_attention_heads,
        orig_vocab_size=config.vocab_size,
        max_position_embeddings=config.max_position_embeddings,
        seq_length=plugin.seq_length,
        model_return_dict=config.return_dict,
    )


@add_model_config_to_megatron_parser("llama")
def parse_llama_config(megatron_lm_plugin, model, batch_data):
    _parse_decoder_config(megatron_lm_plugin, model, batch_data, "Llama2Tokenizer", True)


@add_model_config_to_megatron_parser("glm4_moe")
def parse_glm4_moe_config(megatron_lm_plugin, model, batch_data):
    config, args = model.config, megatron_lm_plugin.megatron_lm_default_args
    _parse_decoder_config(megatron_lm_plugin, model, batch_data, "HuggingFaceTokenizer", False)
    args.update(
        {
            "kv_channels": config.head_dim,
            "position_embedding_type": "rope",
            "original_model_type": config.model_type,
            "qk_layernorm": config.use_qk_norm,
            "add_bias_linear": False,
            "group_query_attention": True,
            "num_query_groups": config.num_key_value_heads,
            "ffn_hidden_size": config.intermediate_size,
            "add_qkv_bias": True,
            "normalization": "RMSNorm",
            "rotary-percent": 0.5,
            "swiglu": True,
            "moe_ffn_hidden_size": config.moe_intermediate_size,
            "moe_shared_expert_intermediate_size": config.moe_intermediate_size,
            "moe_router_pre_softmax": True,
            "moe_router_score_function": "sigmoid",
            "moe_router_enable_expert_bias": True,
            "moe_router_bias_update_rate": 0,
            "moe_router_load_balancing_type": "seq_aux_loss",
            "moe_token_dispatcher_type": "alltoall",
            "moe_router_topk": config.num_experts_per_tok,
            "moe_router_topk_scaling_factor": config.routed_scaling_factor,
            "moe_layer_freq": [0] * config.first_k_dense_replace
            + [1] * (config.num_hidden_layers - config.first_k_dense_replace),
            "num_experts": config.n_routed_experts,
            "moe_grouped_gemm": True,
            "moe_router_dtype": "fp32",
            "moe_permute_fusion": True,
            "moe_aux_loss_coeff": 0,
            "rotary_base": config.rope_theta,
            "rope_type": "rope",
            "rotary_percent": config.partial_rotary_factor,
            "norm_epsilon": 1e-3,
            "use_flash_attn": True,
            "eos_token_id": config.eos_token_id,
        }
    )
    if getattr(config, "fp8_param", False):
        args.update(
            fp8=config.fp8,
            fp8_param=config.fp8_param,
            fp8_param_gather=config.fp8_param_gather,
            fp8_recipe=config.fp8_recipe,
        )
    args["bf16"] = config.bf16
    args["untie_embeddings_and_output_weights"] = not config.tie_word_embeddings
    logger.info(f"Parsed GLM4 MoE config: {args}")


@dataclass
class BnbQuantizationConfig:
    load_in_8bit: bool = False
    llm_int8_threshold: float = 6.0
    load_in_4bit: bool = False
    # "fp4" or "nf4"
    bnb_4bit_quant_type: str = "fp4"
    bnb_4bit_use_double_quant: bool = False
    # "fp32", "fp16", "bf16" or a dtype, as `torch_dtype` is
    bnb_4bit_compute_dtype: str = "fp16"
    torch_dtype: torch.dtype = None
    skip_modules: list[str] = None
    keep_in_fp32_modules: list[str] = None

    def __post_init__(self):
        if not isinstance(self.load_in_8bit, bool):
            raise ValueError("load_in_8bit must be a boolean")
        if not isinstance(self.load_in_4bit, bool):
            raise ValueError("load_in_4bit must be a boolean")
        if self.load_in_4bit == self.load_in_8bit:
            raise ValueError(f"load_in_4bit and load_in_8bit can't be both {self.load_in_4bit}")

        if not isinstance(self.llm_int8_threshold, (int, float)):
            raise ValueError("llm_int8_threshold must be a float or an int")

        if not isinstance(self.bnb_4bit_quant_type, str):
            raise ValueError("bnb_4bit_quant_type must be a string")
        if self.bnb_4bit_quant_type not in ["fp4", "nf4"]:
            raise ValueError(f"bnb_4bit_quant_type must be in ['fp4','nf4'] but found {self.bnb_4bit_quant_type}")

        if not isinstance(self.bnb_4bit_use_double_quant, bool):
            raise ValueError("bnb_4bit_use_double_quant must be a boolean")

        if isinstance(self.bnb_4bit_compute_dtype, str):
            if self.bnb_4bit_compute_dtype not in _DTYPES:
                raise ValueError(
                    f"bnb_4bit_compute_dtype must be in ['fp32','fp16','bf16'] but found {self.bnb_4bit_compute_dtype}"
                )
            self.bnb_4bit_compute_dtype = _DTYPES[self.bnb_4bit_compute_dtype]
        elif not isinstance(self.bnb_4bit_compute_dtype, torch.dtype):
            raise ValueError("bnb_4bit_compute_dtype must be a string or a torch.dtype")

        if self.skip_modules is not None and not isinstance(self.skip_modules, list):
            raise ValueError("skip_modules must be a list of strings")

        if self.keep_in_fp32_modules is not None and not isinstance(self.keep_in_fp32_modules, list):
            raise ValueError("keep_in_fp_32_modules must be a list of strings")

        self.target_dtype = CustomDtype.INT4 if self.load_in_4bit else torch.int8

        if self.load_in_4bit and self.llm_int8_threshold != 6.0:
            warnings.warn("llm_int8_threshold can only be used for model loaded in 8bit")

        if isinstance(self.torch_dtype, str):
            if self.torch_dtype not in _DTYPES:
                raise ValueError(f"torch_dtype must be in ['fp32','fp16','bf16'] but found {self.torch_dtype}")
            self.torch_dtype = _DTYPES[self.torch_dtype]

        if self.torch_dtype is None:
            self.torch_dtype = torch.float16 if self.load_in_8bit else self.bnb_4bit_compute_dtype

        if not isinstance(self.torch_dtype, torch.dtype):
            raise ValueError("torch_dtype must be a torch.dtype")


def get_module_class_from_name(module, name):
    # The class of the first module called `name`, in depth-first order from `module` itself.
    return next((type(m) for m in module.modules() if type(m).__name__ == name), None)
