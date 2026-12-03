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

from __future__ import annotations

import contextlib
import functools
import inspect
import json
import math
import os
import re
import shutil
import warnings
from collections import OrderedDict, defaultdict
from contextlib import contextmanager
from functools import partial
from types import MethodType
from typing import Any, Callable, Union

import torch
import torch.utils.hooks as hooks

from accelerate.utils.dataclasses import FP8BackendType

from .big_modeling import _attach_context_parallel_hooks, _refuse_recurrent_layers_under_sequence_parallelism
from .checkpointing import load_accelerator_state, load_custom_state, save_accelerator_state, save_custom_state
from .data_loader import DataLoaderDispatcher, prepare_data_loader, skip_first_batches
from .logging import get_logger
from .optimizer import AcceleratedOptimizer
from .parallelism_config import ParallelismConfig
from .scheduler import AcceleratedScheduler
from .state import AcceleratorState, GradientState, PartialState
from .tracking import LOGGER_TYPE_TO_CLASS, GeneralTracker, filter_trackers
from .utils import (
    MODEL_NAME,
    SAFE_WEIGHTS_INDEX_NAME,
    SAFE_WEIGHTS_NAME,
    SAFE_WEIGHTS_PATTERN_NAME,
    WEIGHTS_INDEX_NAME,
    WEIGHTS_NAME,
    WEIGHTS_PATTERN_NAME,
    AORecipeKwargs,
    AutocastKwargs,
    DataLoaderConfiguration,
    DeepSpeedPlugin,
    DistributedDataParallelKwargs,
    DistributedType,
    DynamoBackend,
    FullyShardedDataParallelPlugin,
    GradientAccumulationPlugin,
    GradScalerKwargs,
    InitProcessGroupKwargs,
    KwargsHandler,
    LoggerType,
    MegatronLMPlugin,
    PrecisionType,
    ProfileKwargs,
    ProjectConfiguration,
    RNGType,
    TERecipeKwargs,
    TorchDynamoPlugin,
    TorchTensorParallelPlugin,
    apply_fp8_autowrap,
    check_os_kernel,
    clean_state_dict_for_safetensors,
    compare_versions,
    convert_model,
    convert_model_to_fp8_ao,
    convert_outputs_to_fp32,
    ensure_weights_retied,
    extract_model_from_parallel,
    find_tied_parameters,
    fsdp2_apply_ac,
    fsdp2_canonicalize_names,
    fsdp2_prepare_model,
    fsdp2_switch_optimizer_parameters,
    gather,
    gather_object,
    get_fsdp2_grad_scaler,
    get_grad_scaler,
    get_mixed_precision_context_manager,
    get_model_tp_size,
    get_pretty_name,
    get_torch_accelerator_backend,
    has_offloaded_params,
    is_bf16_available,
    is_bitsandbytes_multi_backend_available,
    is_deepspeed_available,
    is_lomo_available,
    is_megatron_lm_available,
    is_npu_available,
    is_torch_xla_available,
    is_torchao_available,
    is_transformer_engine_available,
    is_xpu_available,
    load_fsdp_model,
    load_fsdp_optimizer,
    model_has_dtensor,
    pad_across_processes,
    parse_choice_from_env,
    recursively_apply,
    reduce,
    release_memory,
    retie_parameters,
    save,
    save_fsdp_model,
    save_fsdp_optimizer,
    wait_for_everyone,
)
from .utils.constants import PROFILE_PATTERN_NAME
from .utils.modeling import _get_parameter_id, get_state_dict_offloaded_model
from .utils.other import compile_regions, compile_regions_deepspeed, compile_regions_fsdp2, is_compiled_module


if is_deepspeed_available():
    from .utils import (
        DeepSpeedEngineWrapper,
        DeepSpeedOptimizerWrapper,
        DeepSpeedSchedulerWrapper,
        DummyOptim,
        DummyScheduler,
        map_pytorch_optim_to_deepspeed,
    )

if is_megatron_lm_available():
    from .utils import (
        MegatronEngine,
        MegatronLMDummyDataLoader,
        MegatronLMDummyScheduler,
        MegatronLMOptimizerWrapper,
        MegatronLMSchedulerWrapper,
        megatron_lm_initialize,
        megatron_lm_prepare_data_loader,
        megatron_lm_prepare_model_optimizer_scheduler,
    )

if torch.distributed.is_available():
    from torch.distributed.algorithms.join import Join

if is_torch_xla_available():
    import torch_xla.core.xla_model as xm
    import torch_xla.distributed.xla_multiprocessing as xmp

if is_npu_available(check_device=False):
    import torch_npu  # noqa: F401

try:
    from torch.optim.lr_scheduler import LRScheduler
except ImportError:
    from torch.optim.lr_scheduler import _LRScheduler as LRScheduler

logger = get_logger(__name__)

_split_batches = object()

Module = torch.nn.Module
Optimizer = torch.optim.Optimizer
DataLoader = torch.utils.data.DataLoader

_DEVICE_MAP_ERROR = (
    "You can't train a model that has been loaded with `device_map='auto'` in any distributed mode."
    " Please rerun your script specifying `--num_processes=1` or by launching with `python {{myscript.py}}`."
)
_NO_DS_OR_MEGATRON = (DistributedType.DEEPSPEED, DistributedType.MEGATRON_LM)


def _env_flag(name):
    return os.environ.get(name, "false").lower() == "true"


def _checkpoint_number(folder):
    return int(re.findall(r"[\/]?([0-9]+)(?=[^\/]*$)", folder)[0])


def _run_on(self, function, state_method, decorator_name, *index):
    # `self` is the decorated function itself when one of the `on_*` methods is applied inside the class body.
    if function is None:
        if "Accelerator." not in self.__qualname__:
            raise ValueError(
                f"The `{decorator_name}` decorator must be called with a function on an instantiated `Accelerator` object."
            )
        function = self

    def _inner(*args, **kwargs):
        return getattr(PartialState(), state_method)(function, *index)(*args, **kwargs)

    return _inner


class Accelerator:
    def __init__(
        self,
        device_placement: bool = True,
        split_batches: bool = _split_batches,
        mixed_precision: PrecisionType | str | None = None,
        gradient_accumulation_steps: int = 1,
        cpu: bool = False,
        dataloader_config: DataLoaderConfiguration | None = None,
        deepspeed_plugin: DeepSpeedPlugin | dict[str, DeepSpeedPlugin] | None = None,
        fsdp_plugin: FullyShardedDataParallelPlugin | None = None,
        torch_tp_plugin: TorchTensorParallelPlugin | None = None,
        megatron_lm_plugin: MegatronLMPlugin | None = None,
        rng_types: list[str | RNGType] | None = None,
        log_with: str | LoggerType | GeneralTracker | list[str | LoggerType | GeneralTracker] | None = None,
        project_dir: str | os.PathLike | None = None,
        project_config: ProjectConfiguration | None = None,
        gradient_accumulation_plugin: GradientAccumulationPlugin | None = None,
        step_scheduler_with_optimizer: bool = True,
        kwargs_handlers: list[KwargsHandler] | None = None,
        dynamo_backend: DynamoBackend | str | None = None,
        dynamo_plugin: TorchDynamoPlugin | None = None,
        deepspeed_plugins: DeepSpeedPlugin | dict[str, DeepSpeedPlugin] | None = None,
        parallelism_config: ParallelismConfig | None = None,
    ):
        self.trackers = []
        self.project_configuration = project_config or ProjectConfiguration(project_dir=project_dir)
        if project_dir is not None and self.project_dir is None:
            self.project_configuration.set_directories(project_dir)

        if mixed_precision is not None:
            mixed_precision = str(mixed_precision)
            if mixed_precision not in PrecisionType:
                raise ValueError(
                    f"Unknown mixed_precision mode: {mixed_precision}. Choose between {PrecisionType.list()}"
                )
        if torch_tp_plugin is not None:
            warnings.warn(
                "`TorchTensorParallelPlugin` is deprecated and will be removed in a future version of Accelerate. "
                "Please use the `ParallelismConfig` with `tp_size` instead.",
                FutureWarning,
            )

        if dynamo_plugin is not None and dynamo_backend is not None:
            raise ValueError("You cannot pass in both `dynamo_plugin` and `dynamo_backend`, please only pass in one.")
        if dynamo_backend is not None:
            dynamo_plugin = TorchDynamoPlugin(backend=dynamo_backend)
        elif dynamo_plugin is None:
            dynamo_plugin = TorchDynamoPlugin()

        if deepspeed_plugins is not None and deepspeed_plugin is not None:
            raise ValueError("You cannot pass in both `deepspeed_plugins` and `deepspeed_plugin`.")
        if deepspeed_plugin is not None:
            deepspeed_plugins = deepspeed_plugin

        deepspeed_state_exists = (
            AcceleratorState._shared_state != {} and AcceleratorState().distributed_type == DistributedType.DEEPSPEED
        )
        if deepspeed_plugins is None:
            if deepspeed_state_exists:
                deepspeed_plugins = AcceleratorState().deepspeed_plugins
            elif _env_flag("ACCELERATE_USE_DEEPSPEED"):
                deepspeed_plugins = DeepSpeedPlugin()
        else:
            if deepspeed_state_exists and AcceleratorState().deepspeed_plugins is not None:
                raise NotImplementedError(
                    "You cannot pass in a `deepspeed_plugin` when creating a second `Accelerator`. "
                    "Please make sure the first `Accelerator` is initialized with all the plugins you want to use."
                )
            if isinstance(deepspeed_plugins, dict) and not all(
                isinstance(plugin, DeepSpeedPlugin) for plugin in deepspeed_plugins.values()
            ):
                raise TypeError("`deepspeed_plugin` must be a DeepSpeedPlugin object.")

        if deepspeed_plugins is not None:
            os.environ["ACCELERATE_USE_DEEPSPEED"] = "true"
            if not is_deepspeed_available():
                raise ImportError("DeepSpeed is not installed => run `pip install deepspeed` or build it from source.")
            device_type, _ = get_torch_accelerator_backend()
            minimum_version = {"mlu": "0.15.2", "musa": "0.14.3"}.get(device_type, "0.9.3")
            if compare_versions("deepspeed", "<", minimum_version):
                raise ImportError(f"DeepSpeed version must be >= {minimum_version}. Please update DeepSpeed.")
            self.deepspeed_engine_wrapped = None

        if fsdp_plugin is None:
            if _env_flag("ACCELERATE_USE_FSDP"):
                fsdp_plugin = FullyShardedDataParallelPlugin()
        else:
            if not isinstance(fsdp_plugin, FullyShardedDataParallelPlugin):
                raise TypeError("`fsdp_plugin` must be a FullyShardedDataParallelPlugin object.")
            os.environ["ACCELERATE_USE_FSDP"] = "true"

        if megatron_lm_plugin is None:
            if _env_flag("ACCELERATE_USE_MEGATRON_LM"):
                megatron_lm_plugin = MegatronLMPlugin()
        else:
            if not isinstance(megatron_lm_plugin, MegatronLMPlugin):
                raise TypeError("`megatron_lm_plugin` must be a MegatronLMPlugin object.")
            os.environ["ACCELERATE_USE_MEGATRON_LM"] = "true"
        if megatron_lm_plugin and not is_megatron_lm_available():
            raise ImportError("Megatron is not installed. please build it from source.")

        handler_attributes = {
            DistributedDataParallelKwargs: "ddp_handler",
            GradScalerKwargs: "scaler_handler",
            InitProcessGroupKwargs: "init_handler",
            AutocastKwargs: "autocast_handler",
            ProfileKwargs: "profile_handler",
            AORecipeKwargs: "ao_recipe_handler",
            TERecipeKwargs: "te_recipe_handler",
        }
        for attribute in handler_attributes.values():
            setattr(self, attribute, None)
        self.has_lomo_optimizer = False
        self.has_fp8_handler = False
        seen = set()
        for handler in kwargs_handlers or []:
            assert isinstance(handler, KwargsHandler), (
                f"Unsupported kwargs handler passed: {handler}, must be one that inherits `accelerate.utils.KwargsHandler`."
            )
            if handler.__class__ in seen:
                raise ValueError(f"You can only pass one {handler.__class__} in `kwargs_handlers`.")
            seen.add(handler.__class__)
            attribute = handler_attributes[handler.__class__]
            setattr(self, attribute, handler)
            self.has_fp8_handler |= "recipe_handler" in attribute

        if parallelism_config is None:
            if torch_tp_plugin is not None:
                parallelism_config = ParallelismConfig(tp_size=torch_tp_plugin.tp_size)
            elif _env_flag("ACCELERATE_USE_PARALLELISM_CONFIG"):
                parallelism_config = ParallelismConfig()

        self.state = AcceleratorState(
            mixed_precision=mixed_precision,
            cpu=cpu,
            dynamo_plugin=dynamo_plugin,
            deepspeed_plugin=deepspeed_plugins,
            fsdp_plugin=fsdp_plugin,
            megatron_lm_plugin=megatron_lm_plugin,
            parallelism_config=parallelism_config,
            _from_accelerator=True,
            **(self.init_handler.to_kwargs() if self.init_handler is not None else {}),
        )

        if self.parallelism_config:
            self.state.device_mesh = self.parallelism_config.get_device_mesh(self.device.type)
            self.parallelism_config._validate_accelerator(self)

        self.fp8_enabled = self.state.mixed_precision == "fp8" or mixed_precision == "fp8"

        if self.fp8_enabled and not self.has_fp8_handler:
            backend = self.fp8_backend
            if backend == FP8BackendType.AO:
                self.ao_recipe_handler = AORecipeKwargs()
            elif backend == FP8BackendType.TE:
                self.te_recipe_handler = TERecipeKwargs()
            elif backend == FP8BackendType.NO:
                if is_torchao_available():
                    logger.info("Found `torchao` installed, using it for FP8 training.")
                    self.ao_recipe_handler = AORecipeKwargs()
                elif is_transformer_engine_available():
                    logger.info("Found `transformer-engine` installed, using it for FP8 training.")
                    self.te_recipe_handler = TERecipeKwargs()
                else:
                    raise ImportError(
                        "Tried to train with `fp8` and auto-detect backend, but no FP8-compatible backend was installed. "
                        "Valid backends are: `torchao` and `transformer-engine`."
                    )
            self.has_fp8_handler = True

        self.delayed_fp8_autocast = False
        if self.has_fp8_handler:
            if not self.fp8_enabled and self.distributed_type not in (
                DistributedType.FSDP,
                DistributedType.DEEPSPEED,
            ):
                raise ValueError("Passing in an FP8 configuration requires setting `mixed_precision='fp8'`.")
            self.delayed_fp8_autocast = self.fp8_backend == "TE" and self.distributed_type in (
                DistributedType.MULTI_GPU,
                DistributedType.FSDP,
            )

        if (
            self.fp8_backend == FP8BackendType.AO
            and self.state.distributed_type == DistributedType.FSDP
            and self.state.fsdp_plugin.cpu_ram_efficient_loading
        ):
            raise ValueError(
                "torchao with FSDP2 and cpu_ram_efficient_loading is not supported, setting `cpu_ram_efficient_loading` to False will fix the issue and work as intended."
            )

        trackers = filter_trackers(log_with, self.logging_dir)
        if len(trackers) < 1 and log_with is not None:
            warnings.warn(f"`log_with={log_with}` was passed but no supported trackers are currently installed.")
        self.log_with = trackers

        if (
            mixed_precision != "bf16"
            and getattr(self.state, "downcast_bfloat", False)
            and self.state.distributed_type != DistributedType.XLA
        ):
            raise ValueError("Can only use `downcast_bf16` when using `mixed_precision='bf16'` and on a TPU")

        if gradient_accumulation_plugin is None:
            gradient_accumulation_plugin = GradientAccumulationPlugin(
                num_steps=int(
                    parse_choice_from_env("ACCELERATE_GRADIENT_ACCUMULATION_STEPS", gradient_accumulation_steps)
                )
            )
        elif gradient_accumulation_steps != 1:
            raise ValueError(
                "You can only pass one of `gradient_accumulation_steps` and `gradient_accumulation_plugin`. Please only pass in the created `GradientAccumulationPlugin` object."
            )
        self.gradient_state = GradientState(gradient_accumulation_plugin=gradient_accumulation_plugin)

        self.device_placement = device_placement
        self.dataloader_config = dataloader_config or DataLoaderConfiguration()
        self.step_scheduler_with_optimizer = step_scheduler_with_optimizer

        self.scaler = None
        self.native_amp = False
        amp_capable = self.distributed_type not in _NO_DS_OR_MEGATRON
        if self.state.mixed_precision == "fp16" and self.device.type != "cpu" and amp_capable:
            supports_fp16 = torch.amp.is_autocast_available(self.device.type) and self.device.type != "tpu"
            _, device_module = get_torch_accelerator_backend()
            if hasattr(device_module, "get_amp_supported_dtype"):
                supports_fp16 = supports_fp16 and torch.float16 in device_module.get_amp_supported_dtype()
            if not supports_fp16 or is_torch_xla_available(check_is_tpu=True):
                raise ValueError(f"fp16 mixed precision is not supported on {self.device.type!r}.")
            self.native_amp = True
            kwargs = self.scaler_handler.to_kwargs() if self.scaler_handler is not None else {}
            if self.is_fsdp2:
                self.scaler = get_fsdp2_grad_scaler(device=self.device.type, **kwargs)
            else:
                self.scaler = get_grad_scaler(self.distributed_type, **kwargs)
        elif self.state.mixed_precision == "bf16" and amp_capable:
            self.native_amp = self.device.type in ["cpu", "xpu", "hpu"] or is_bf16_available(True)
            if not self.native_amp and not is_torch_xla_available():
                raise ValueError("bf16 mixed precision requires a supported device.")
        elif self.fp8_enabled:
            self.native_amp = True

        self.step = 0

        self._optimizers = []
        self._models = []
        self._schedulers = []
        self._dataloaders = []
        self._custom_objects = []

        self._load_model_state_pre_hook = OrderedDict()
        self._save_model_state_pre_hook = OrderedDict()

        self.rng_types = ["generator"] if rng_types is None else rng_types

        # Cross-process breakpoint flag, see `set_trigger` / `check_trigger`.
        self.flag_tensor = None

        check_os_kernel()

    @property
    def deepspeed_plugin(self):
        return self.state.deepspeed_plugin

    @property
    def use_distributed(self):
        return self.state.use_distributed

    @property
    def multi_device(self):
        return self.use_distributed and self.distributed_type in (
            DistributedType.MULTI_GPU,
            DistributedType.MULTI_MLU,
            DistributedType.MULTI_SDAA,
            DistributedType.MULTI_MUSA,
            DistributedType.MULTI_SUPA,
            DistributedType.MULTI_NPU,
            DistributedType.MULTI_XPU,
            DistributedType.MULTI_HPU,
            DistributedType.MULTI_NEURON,
        )

    @property
    def distributed_type(self):
        return self.state.distributed_type

    @property
    def num_processes(self):
        return self.state.num_processes

    @property
    def process_index(self):
        return self.state.process_index

    @property
    def local_process_index(self):
        return self.state.local_process_index

    @property
    def device(self):
        return self.state.device

    @property
    def split_batches(self):
        return self.dataloader_config.split_batches

    @property
    def dispatch_batches(self):
        return self.dataloader_config.dispatch_batches

    @property
    def even_batches(self):
        return self.dataloader_config.even_batches

    @even_batches.setter
    def even_batches(self, value: bool):
        self.dataloader_config.even_batches = value

    @property
    def use_seedable_sampler(self):
        return self.dataloader_config.use_seedable_sampler

    @property
    def non_blocking(self):
        return self.dataloader_config.non_blocking

    @property
    def use_stateful_dataloader(self):
        return getattr(self.dataloader_config, "use_stateful_dataloader", False)

    @property
    def project_dir(self):
        return self.project_configuration.project_dir

    @property
    def logging_dir(self):
        return self.project_configuration.logging_dir

    @property
    def save_iteration(self):
        return self.project_configuration.iteration

    @property
    def is_main_process(self):
        return self.state.is_main_process

    @property
    def is_local_main_process(self):
        return self.state.is_local_main_process

    @property
    def is_last_process(self):
        return self.process_index == self.num_processes - 1

    @property
    def mixed_precision(self):
        return self.state.mixed_precision

    @property
    def is_fsdp2(self):
        return self.state.is_fsdp2

    @property
    def is_composable_parallelism_enabled(self):
        return self.is_fsdp2

    @property
    def parallelism_config(self) -> Union[ParallelismConfig, None]:
        return self.state.parallelism_config

    @property
    def torch_device_mesh(self):
        return self.state.device_mesh

    @property
    def should_save_model(self):
        # With a parallelism config every process saves for now, whatever its rank in the mesh.
        return self.parallelism_config is not None or self.state.is_local_main_process

    def _mesh_rank(self, enabled_attribute, dim, description) -> int:
        config = self.parallelism_config
        if not config:
            raise RuntimeError(f"{description} is not configured. Set `parallelism_config` first.")
        return self.torch_device_mesh.get_local_rank(dim) if getattr(config, enabled_attribute) else 0

    @property
    def tensor_parallel_rank(self) -> int:
        return self._mesh_rank("tp_enabled", "tp", "Tensor parallelism")

    @property
    def pipeline_parallel_rank(self) -> int:
        raise NotImplementedError("Pipeline parallelism is currently not supported in Accelerate.")

    @property
    def context_parallel_rank(self) -> int:
        raise NotImplementedError("Context parallelism is currently not supported in Accelerate.")

    @property
    def data_parallel_rank(self) -> int:
        return self._mesh_rank("dp_replicate_enabled", "dp_replicate", "Data parallelism")

    @property
    def data_parallel_shard_rank(self) -> int:
        return self._mesh_rank("dp_shard_enabled", "dp_shard", "Shard-based data parallelism")

    @contextmanager
    def split_between_processes(self, inputs: list | tuple | dict | torch.Tensor, apply_padding: bool = False):
        with PartialState().split_between_processes(inputs, apply_padding=apply_padding) as inputs:
            yield inputs

    def on_main_process(self, function: Callable[..., Any] | None = None):
        return _run_on(self, function, "on_main_process", "on_main_process")

    def on_local_main_process(self, function: Callable[..., Any] | None = None):
        return _run_on(self, function, "on_local_main_process", "on_local_main_process")

    def on_last_process(self, function: Callable[..., Any]):
        return _run_on(self, function, "on_last_process", "on_last_process")

    def on_process(self, function: Callable[..., Any] | None = None, process_index: int | None = None):
        if self is not None and process_index is not None and function is None:
            return partial(self.on_process, process_index=process_index)
        return _run_on(self, function, "on_process", "on_main_process", process_index)

    def on_local_process(self, function: Callable[..., Any] | None = None, local_process_index: int | None = None):
        if self is not None and local_process_index is not None and function is None:
            return partial(self.on_local_process, local_process_index=local_process_index)
        return _run_on(self, function, "on_local_process", "on_main_process", local_process_index)

    @contextmanager
    def main_process_first(self):
        with self.state.main_process_first():
            yield

    @contextmanager
    def local_main_process_first(self):
        with self.state.local_main_process_first():
            yield

    @contextmanager
    def no_sync(self, model):
        if self.is_fsdp2:
            model.set_requires_gradient_sync(False)
            try:
                yield
            finally:
                model.set_requires_gradient_sync(True)
            return
        context = contextlib.nullcontext
        if self.use_distributed and (
            self.distributed_type != DistributedType.DEEPSPEED or self.state.deepspeed_plugin.zero_stage < 2
        ):
            context = getattr(model, "no_sync", context)
        with context():
            yield

    @staticmethod
    @contextmanager
    def trigger_sync_in_backward(model):
        if not isinstance(model, torch.nn.parallel.DistributedDataParallel):
            yield
            return

        previous = model.require_backward_grad_sync, model.require_forward_param_sync
        model.require_backward_grad_sync = model.require_forward_param_sync = True
        # The forward pass ran under `no_sync`, so DDP has to be told that the coming backward synchronizes.
        model.reducer.prepare_for_backward([])
        try:
            yield
        finally:
            model.require_backward_grad_sync, model.require_forward_param_sync = previous

    def _do_sync(self):
        state = self.gradient_state
        if state.sync_with_dataloader and state.end_of_dataloader:
            self.step = 0
            state._set_sync_gradients(True)
        else:
            self.step += 1
            state._set_sync_gradients(self.step % state.num_steps == 0)

    @property
    def sync_gradients(self):
        return self.gradient_state.sync_gradients

    @sync_gradients.setter
    def sync_gradients(self, sync_gradients):
        self.gradient_state.sync_gradients = sync_gradients

    @property
    def gradient_accumulation_steps(self):
        return self.gradient_state.num_steps

    @gradient_accumulation_steps.setter
    def gradient_accumulation_steps(self, gradient_accumulation_steps):
        self.gradient_state.plugin_kwargs.update({"num_steps": gradient_accumulation_steps})

    @contextmanager
    def accumulate(self, *models):
        self._do_sync()
        allow_gradient_sync = self.sync_gradients or (
            self.use_distributed and self.gradient_state.plugin_kwargs.get("sync_each_batch", False)
        )
        with contextlib.ExitStack() as stack:
            for model in models:
                stack.enter_context(contextlib.nullcontext() if allow_gradient_sync else self.no_sync(model))
            yield

    @contextmanager
    def join_uneven_inputs(self, joinables, even_batches=None):
        if not self.multi_device:
            if self.distributed_type != DistributedType.NO:
                warnings.warn(
                    "Joining uneven inputs is only supported for multi-GPU training, as a result `join_uneven_inputs` will have no effect."
                )
            with contextlib.nullcontext(joinables):
                yield
            return

        overridden = []
        if even_batches is None:
            even_batches = self.even_batches
        else:
            iterable_dl_seen = False
            for dataloader in self._dataloaders:
                if isinstance(dataloader, DataLoaderDispatcher):
                    iterable_dl_seen = True
                    continue
                overridden.append((dataloader.batch_sampler, dataloader.batch_sampler.even_batches))
                dataloader.batch_sampler.even_batches = even_batches
            if iterable_dl_seen:
                warnings.warn(
                    "Overriding even_batches is only supported for map-style datasets, yet some dataloaders given were iterable"
                )
        try:
            with Join(joinables, enable=not even_batches, throw_on_early_termination=False):
                yield
        finally:
            for batch_sampler, value in overridden:
                batch_sampler.even_batches = value

    def print(self, *args, **kwargs):
        self.state.print(*args, **kwargs)

    def _prepare_one(self, obj, first_pass=False, device_placement=None):
        # Schedulers go in a second pass so that they find their optimizer already wrapped.
        if first_pass:
            if isinstance(obj, DataLoader):
                return self.prepare_data_loader(obj, device_placement=device_placement)
            if isinstance(obj, Module):
                return self.prepare_model(obj, device_placement=device_placement)
            if isinstance(obj, Optimizer):
                return self.prepare_optimizer(obj, device_placement=device_placement)
        elif isinstance(obj, LRScheduler):
            return self.prepare_scheduler(obj)
        return obj

    def _prepare_all_but_models(self, args):
        result = [obj if isinstance(obj, Module) else self._prepare_one(obj, first_pass=True) for obj in args]
        return [obj if isinstance(obj, Module) else self._prepare_one(obj) for obj in result]

    def _mark_prepared(self, items):
        for item in items:
            if any(
                item in container
                for container in (self._dataloaders, self._models, self._optimizers, self._schedulers)
            ):
                item._is_accelerate_prepared = True

    def _refuse_device_map(self, model):
        if (
            self.verify_device_map(model)
            and self.distributed_type != DistributedType.NO
            and not _env_flag("ACCELERATE_BYPASS_DEVICE_MAP")
        ):
            raise ValueError(_DEVICE_MAP_ERROR)

    def prepare(self, *args, device_placement=None):
        if device_placement is None:
            device_placement = [None for _ in args]
        elif self.distributed_type in _NO_DS_OR_MEGATRON:
            raise ValueError("You can't customize device placements with DeepSpeed or Megatron-LM.")
        elif len(device_placement) != len(args):
            raise ValueError(
                f"`device_placement` should be a list with {len(args)} elements (the number of objects passed)."
            )

        model_count = 0
        for obj in args:
            if isinstance(obj, Module):
                self._refuse_device_map(obj)
                model_count += 1
        optimizer_count = sum(isinstance(obj, Optimizer) for obj in args)

        if self.distributed_type == DistributedType.DEEPSPEED and model_count > 1:
            raise AssertionError("You can't use same `Accelerator()` instance with multiple models when using DeepSpeed")

        if self.distributed_type == DistributedType.XLA:
            model_device, optimizer_device = self._get_devices()
            if model_device is not None and optimizer_device is not None and model_device != optimizer_device:
                raise ValueError(
                    "The model and the optimizer parameters are not on the same device, which probably means you "
                    "created an optimizer around your model **before** putting on the device. Make sure the line "
                    "model.to(device) is before the optimizer creation in your script or remove it entirely and use "
                    "the flag default value for `device_placement` in your `Accelerator` to let it handle that "
                    "part for you."
                )

        if self.is_fsdp2:
            if model_count < 1 and optimizer_count > 0:
                raise ValueError(
                    "When using FSDP2, an optimizer must be passed together with its model to `Accelerator.prepare()`"
                    " as the optimizer needs to have its parameters modified after the model is converted."
                )
            if model_count > 1:
                raise ValueError("Only one model is supported when using FSDP2")

        config = self.parallelism_config
        if config and config.tp_enabled:
            args = self._prepare_tp(*args)
            self._mark_prepared(args)
        if config and config.cp_enabled:
            args = self._prepare_cp(*args)

        if self.distributed_type != DistributedType.MEGATRON_LM:
            if self.fp8_backend == FP8BackendType.TE:
                args = self._prepare_te(*args)
            elif self.fp8_backend == FP8BackendType.AO:
                args = self._prepare_ao(*args)
        if self.distributed_type == DistributedType.DEEPSPEED:
            result = self._prepare_deepspeed(*args)
        elif self.distributed_type == DistributedType.MEGATRON_LM:
            result = self._prepare_megatron_lm(*args)
        elif self.is_fsdp2:
            result = self._prepare_fsdp2(*args)
        else:
            old_named_params = self._get_parameters_to_remap(*args)
            result = tuple(
                self._prepare_one(obj, first_pass=True, device_placement=d) for obj, d in zip(args, device_placement)
            )
            result = tuple(self._prepare_one(obj, device_placement=d) for obj, d in zip(result, device_placement))
            if old_named_params:
                self._remap_optimizer_parameters(old_named_params, *result)

        self._mark_prepared(result)
        return result if len(result) > 1 else result[0]

    def _get_parameters_to_remap(self, *args):
        # Parameters that moving or wrapping the model replaces by new objects, which the optimizer must follow.
        if self.distributed_type == DistributedType.FSDP:
            if not self.state.fsdp_plugin.use_orig_params:
                return {}
            return {name: param for name, param in self._get_named_parameters(*args).items() if param.is_meta}
        if self.device.type in ("tpu", "xla"):
            return self._get_named_parameters(*args)
        return {}

    def _remap_optimizer_parameters(self, old_named_params, *args):
        new_named_params = self._get_named_parameters(*args)
        if self.distributed_type == DistributedType.FSDP:
            old_named_params = fsdp2_canonicalize_names(old_named_params)
            new_named_params = {
                name.replace("_fsdp_wrapped_module.", ""): param
                for name, param in fsdp2_canonicalize_names(new_named_params).items()
            }
        mapping = {p: new_named_params[n] for n, p in old_named_params.items() if p is not new_named_params[n]}
        if mapping:
            for obj in args:
                if isinstance(obj, Optimizer):
                    obj._switch_parameters(mapping)

    def _prepare_tp(self, *args):
        from torch.distributed.tensor import DTensor

        result = self._prepare_all_but_models(args)

        for model in args:
            if isinstance(model, Module) and not any(isinstance(p, DTensor) for p in model.parameters()):
                logger.warning(
                    "The model parameters are not sharded by DTensor, we skip the TP preparation. If you are using "
                    "a PreTrained model it is expected and this warning can be ignored."
                )
                return result

        device_mesh = self.torch_device_mesh
        old_named_params = self._get_named_parameters(*result, drop_refs=True)

        if self.is_fsdp2:
            for model in result:
                if not isinstance(model, Module):
                    continue

                from torch.distributed.tensor import Replicate
                from transformers.integrations.tensor_parallel import ReplicateParallel

                for name, param in model.named_parameters():
                    if isinstance(param, DTensor):
                        continue
                    replicated = DTensor.from_local(param, device_mesh=device_mesh["tp"], placements=[Replicate()])
                    module_name, param_type = name.rsplit(".", 1)
                    module = model.get_submodule(module_name)
                    ReplicateParallel().prepare_module_tp(module, device_mesh["tp"])
                    if not isinstance(replicated, torch.nn.Parameter):
                        replicated = torch.nn.Parameter(replicated, requires_grad=param.requires_grad)
                    setattr(module, param_type, replicated)

        new_named_params = self._get_named_parameters(*result, drop_refs=False)
        mapping = {p: new_named_params[n] for n, p in old_named_params.items()}
        if mapping:
            for obj in result:
                if isinstance(obj, Optimizer):
                    for group in obj.param_groups:
                        group["params"] = [mapping[_get_parameter_id(p)] for p in group["params"]]
        return result

    def _prepare_cp(self, *args):
        from torch.distributed.tensor.experimental import context_parallel
        from torch.distributed.tensor.experimental._attention import set_rotate_method

        set_rotate_method(self.parallelism_config.cp_handler.cp_comm_strategy)
        self._cp_context = functools.partial(context_parallel, mesh=self.torch_device_mesh["cp"])
        for arg in args:
            if isinstance(arg, Module):
                _attach_context_parallel_hooks(arg)
        return args

    def _prepare_fsdp2(self, *args):
        result = self._prepare_all_but_models(args)

        model_index = next((i for i in reversed(range(len(result))) if isinstance(result[i], Module)), None)
        if model_index is None:
            return tuple(result)
        model = result[model_index]

        self.state.fsdp_plugin.set_auto_wrap_policy(model)

        from torch.distributed.fsdp import FSDPModule

        if self.state.fsdp_plugin.activation_checkpointing and not isinstance(model, FSDPModule):
            model = fsdp2_apply_ac(self, model)

        dynamo_plugin = self.state.dynamo_plugin
        if dynamo_plugin.backend != DynamoBackend.NO and not is_compiled_module(model):
            if dynamo_plugin.use_regional_compilation:
                torch._dynamo.config.capture_scalar_outputs = True
                torch._dynamo.config.skip_fwd_side_effects_in_bwd_under_checkpoint = True
                model = compile_regions_fsdp2(model, **dynamo_plugin.to_kwargs())
            else:
                model = torch.compile(model, **dynamo_plugin.to_kwargs())

        old_named_params = fsdp2_canonicalize_names(self._get_named_parameters(*result, drop_refs=True))

        # Sharding invalidates the optimizer's references: keep empty placeholders that remember the parameter id.
        for obj in result:
            if isinstance(obj, Optimizer):
                for group in obj.param_groups:
                    for i, p in enumerate(group["params"]):
                        group["params"][i] = torch.empty(1, dtype=p.dtype, device=p.device)
                        group["params"][i].data_ptr = _get_parameter_id(p)

        self._models.append(model)
        model = fsdp2_prepare_model(self, model)
        self._drop_duplicated_model()
        result[model_index] = model

        new_named_params = fsdp2_canonicalize_names(self._get_named_parameters(*result))
        missing_params = [n for n in old_named_params if n not in new_named_params]
        if missing_params:
            tied_weight_names = ["lm_head.weight", "model.embed_tokens.weight", "transformer.wte.weight"]
            if any(name in missing_params for name in tied_weight_names):
                raise ValueError(
                    f"FSDP2 mapping failed (missing: {missing_params}). This is likely due to tied embeddings "
                    f"(config has tie_word_embeddings=True but checkpoint has separate weights).\n"
                    f"To fix, try: Set `model.config.tie_word_embeddings = False` after loading the model.\n"
                )
            raise KeyError(f"Parameters missing after FSDP2 wrapping: {missing_params}")
        mapping = {p: new_named_params[n] for n, p in old_named_params.items()}

        for obj in result:
            if isinstance(obj, Optimizer):
                fsdp2_switch_optimizer_parameters(obj, mapping)
        return result

    def _drop_duplicated_model(self):
        if len(self._models) > 1 and self._models[-2] is self._models[-1]:
            del self._models[-2]

    def _wrap_ddp(self, model, **kwargs):
        if self.ddp_handler is not None:
            kwargs.update(self.ddp_handler.to_kwargs())
        model = torch.nn.parallel.DistributedDataParallel(model, **kwargs)
        if self.ddp_handler is not None:
            self.ddp_handler.register_comm_hook(model)
        return model

    def _check_quantized_model_devices(self, model):
        model_devices = set(model.hf_device_map.values())
        if len(model_devices) > 1 and self.distributed_type != DistributedType.NO:
            raise ValueError(
                "You can't train a model that has been loaded in 8-bit or 4-bit precision on multiple devices in any distributed mode."
                " In order to use 8-bit or 4-bit models that have been loaded across multiple GPUs the solution is to use Naive Pipeline Parallelism."
                " Therefore you should not specify that you are under any distributed regime in your accelerate config."
            )
        if len(model_devices) == 1:
            index = next(iter(model_devices))
            if isinstance(index, torch.device):
                index = index.index
            elif isinstance(index, str):
                index = torch.device(index).index
            index = int(index) if index is not None else None
            if self.device.type == "cpu" and is_bitsandbytes_multi_backend_available():
                pass
            elif torch.device(self.device.type, index) != self.device:
                # A device without index stands for device 0.
                if self.device.index is not None or index != 0:
                    raise ValueError(
                        "You can't train a model that has been loaded in 8-bit or 4-bit precision on a different device than the one "
                        "you're training on. Make sure you loaded the model on the correct device using for example `device_map={'':torch.cuda.current_device()}` or `device_map={'':torch.xpu.current_device()}`"
                    )
        if (
            "cpu" in model_devices and (not is_bitsandbytes_multi_backend_available() or is_xpu_available())
        ) or "disk" in model_devices:
            raise ValueError(
                "You can't train a model that has been loaded in 8-bit or 4-bit precision with CPU or disk offload. "
                "If you want train the 8-bit or 4-bit model in CPU, please install bitsandbytes with multi-backend, see https://huggingface.co/docs/bitsandbytes/main/en/installation#multi-backend"
            )

    def _wrap_fsdp1(self, model):
        from torch.distributed.fsdp.fully_sharded_data_parallel import FullyShardedDataParallel as FSDP

        if not (isinstance(model, FSDP) or (is_compiled_module(model) and isinstance(model._orig_mod, FSDP))):
            fsdp_plugin = self.state.fsdp_plugin
            fsdp_plugin.set_auto_wrap_policy(model)
            fsdp_plugin.param_init_fn = ensure_weights_retied(fsdp_plugin.param_init_fn, model, self.device)

            ignored_modules = fsdp_plugin.ignored_modules
            if isinstance(ignored_modules, str):
                pattern = re.compile(ignored_modules)
                ignored_modules = []
                for name, module in model.named_modules():
                    if pattern.fullmatch(name):
                        # FSDP does not move ignored modules to the device itself.
                        module.to(self.device)
                        ignored_modules.append(module)

            model = FSDP(
                model,
                sharding_strategy=fsdp_plugin.sharding_strategy or fsdp_plugin.reshard_after_forward,
                cpu_offload=fsdp_plugin.cpu_offload,
                auto_wrap_policy=fsdp_plugin.auto_wrap_policy,
                mixed_precision=fsdp_plugin.mixed_precision_policy,
                sync_module_states=fsdp_plugin.sync_module_states,
                backward_prefetch=fsdp_plugin.backward_prefetch,
                forward_prefetch=fsdp_plugin.forward_prefetch,
                use_orig_params=fsdp_plugin.use_orig_params,
                param_init_fn=fsdp_plugin.param_init_fn,
                ignored_modules=ignored_modules,
                limit_all_gathers=fsdp_plugin.limit_all_gathers,
                device_id=self.device,
            )
            if fsdp_plugin.activation_checkpointing:
                from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
                    CheckpointImpl,
                    apply_activation_checkpointing,
                    checkpoint_wrapper,
                )

                apply_activation_checkpointing(
                    model,
                    checkpoint_wrapper_fn=functools.partial(
                        checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT
                    ),
                    auto_wrap_policy=fsdp_plugin.auto_wrap_policy,
                )

        # Under mixed precision, trainable flat parameters loaded in low precision are held in float32, as
        # DeepSpeed does.
        if self.mixed_precision != "no":
            upcasted_log = []
            for module in FSDP.fsdp_modules(model):
                if not module._has_params:
                    continue
                param = module._flat_param
                if param.dtype != torch.float32 and param.device != torch.device("meta") and param.requires_grad:
                    entry = (module.module.__class__.__name__, ", ".join(param._fqns))
                    if entry not in upcasted_log:
                        upcasted_log.append(entry)
                    param.data = param.data.to(torch.float32)
                    module._handle._orig_param_dtype = torch.float32

            if self.is_main_process:
                for name_log, param_log in upcasted_log:
                    warnings.warn(
                        f"Upcasted low precision parameters in {name_log} because mixed precision turned on in FSDP. "
                        f"Affects: {param_log}."
                    )
                if len(upcasted_log) > 0:
                    warnings.warn(
                        "FSDP upcast of low precision parameters may affect the precision of model checkpoints."
                    )

        self._drop_duplicated_model()
        self._models[-1] = model
        return model

    def prepare_model(
        self, model: torch.nn.Module, device_placement: bool | None = None, evaluation_mode: bool = False
    ):
        if device_placement is None:
            device_placement = (
                self.device_placement
                and self.distributed_type != DistributedType.FSDP
                and not model_has_dtensor(model)
            )

        if getattr(model, "_is_accelerate_prepared", False):
            if model not in self._models:
                self._models.append(model)
            return model

        self._models.append(model)
        self._refuse_device_map(model)

        if self.native_amp:
            model._original_forward = model.forward
            autocast_context = get_mixed_precision_context_manager(self.native_amp, self.autocast_handler)
            if hasattr(model.forward, "__func__"):
                model.forward = MethodType(convert_outputs_to_fp32(autocast_context(model.forward.__func__)), model)
            else:
                model.forward = convert_outputs_to_fp32(autocast_context(model.forward))

        if self.fp8_backend == FP8BackendType.TE and not self.delayed_fp8_autocast:
            model = apply_fp8_autowrap(model, self.te_recipe_handler)

        if (getattr(model, "is_loaded_in_8bit", False) or getattr(model, "is_loaded_in_4bit", False)) and getattr(
            model, "hf_device_map", False
        ):
            self._check_quantized_model_devices(model)
        elif device_placement and not self.verify_device_map(model):
            if self.device.type == "tpu":
                # Moving to an XLA device breaks parameter tying.
                tied_params = find_tied_parameters(model)
                model = model.to(self.device)
                retie_parameters(model, tied_params)
            else:
                model = model.to(self.device)

        tp_enabled = self.parallelism_config and self.parallelism_config.tp_enabled
        if evaluation_mode:
            pass
        elif self.multi_device and not tp_enabled:
            if model_has_dtensor(model):
                raise ValueError(
                    "Your model contains `DTensor` parameters, which is incompatible with DDP. Maybe you loaded your model with `device_map='auto'`? Specify `device_map='cuda'` or 'xpu' or 'cpu' instead."
                )
            if any(p.requires_grad for p in model.parameters()):
                if _env_flag("ACCELERATE_BYPASS_DEVICE_MAP"):
                    device_index = None
                elif self.device.type == "hpu":
                    device_index = self.device.index
                else:
                    device_index = self.local_process_index
                model = self._wrap_ddp(
                    model,
                    device_ids=None if device_index is None else [device_index],
                    output_device=device_index,
                )
        elif tp_enabled:
            model_tp_size = get_model_tp_size(model)
            if model_tp_size is None:
                raise NotImplementedError(
                    "Model should undergo tensor parallel before passing it to accelerate."
                    "You can use .from_pretrained(..., tp_plan='auto') if the model supports"
                )
            if model_tp_size != self.parallelism_config.tp_size:
                raise ValueError(
                    f"tp_size in the plugin {self.parallelism_config.tp_size} should be same as model's tp size {model_tp_size}"
                )
        elif self.is_fsdp2:
            raise ValueError(
                "FSDP2 preparation should be done via `accelerate.prepare()`, as it requires a model and an optimizer."
            )
        elif self.distributed_type == DistributedType.FSDP:
            model = self._wrap_fsdp1(model)
        elif self.distributed_type == DistributedType.MULTI_CPU:
            model = self._wrap_ddp(model)
        elif self.distributed_type == DistributedType.XLA and self.state.fork_launched:
            model = xmp.MpModelWrapper(model).to(self.device)

        if self.fp8_backend == FP8BackendType.TE and self.delayed_fp8_autocast:
            model = apply_fp8_autowrap(model, self.te_recipe_handler)

        dynamo_plugin = self.state.dynamo_plugin
        if dynamo_plugin.backend != DynamoBackend.NO and not is_compiled_module(model):
            if dynamo_plugin.use_regional_compilation:
                model = compile_regions(model, **dynamo_plugin.to_kwargs())
            else:
                model = torch.compile(model, **dynamo_plugin.to_kwargs())
        model._is_accelerate_prepared = True
        return model

    def _prepare_ao(self, *args):
        if not is_torchao_available():
            raise ImportError(
                "`torchao` was not found on your system or is too old of a version. Please ensure that `torchao >= 0.6.1` is installed"
            )
        models = [obj for obj in args if isinstance(obj, Module)]
        optimizers = [obj for obj in args if isinstance(obj, Optimizer)]
        for model in models:
            convert_model_to_fp8_ao(
                model,
                config=self.ao_recipe_handler.config,
                module_filter_func=self.ao_recipe_handler.module_filter_func,
            )

        if self.is_fsdp2 and optimizers and self.ao_recipe_handler.config.enable_fsdp_float8_all_gather:
            from torchao.float8 import precompute_float8_dynamic_scale_for_fsdp

            optimizers[0].register_step_post_hook(
                lambda *args, **kwargs: precompute_float8_dynamic_scale_for_fsdp(models[0])
            )
        return args

    def _prepare_te(self, *args):
        if not is_transformer_engine_available():
            raise ImportError(
                "`transformer_engine` was not found on your system. Please ensure that `transformer_engine` is installed"
            )
        result = list(args)
        models = [obj for obj in result if isinstance(obj, Module)]
        optimizers = [obj for obj in result if isinstance(obj, Optimizer)]
        if not models and not optimizers:
            return result
        if not models or not optimizers:
            raise ValueError(
                "You must pass a model and an optimizer together to `accelerate.prepare()` when using TransformerEngine."
            )
        if len(models) > 1 or len(optimizers) > 1:
            raise ValueError(
                f"You can't use multiple models ({len(models)}) or optimizers {len(optimizers)} with TransformerEngine."
            )
        model = models[0]
        old_named_params = self._get_named_parameters(model)
        with torch.no_grad():
            convert_model(model)
        new_named_params = self._get_named_parameters(model)
        mapping = {p: new_named_params[n] for n, p in old_named_params.items()}
        for group in optimizers[0].param_groups:
            group["params"] = [mapping[p] for p in group["params"]]
        return result

    def _prepare_deepspeed(self, *args):
        import deepspeed

        plugin = self.deepspeed_plugin
        tp_size = plugin.deepspeed_config.get("tensor_parallel", {}).get("autotp_size", 0)

        pc = self.parallelism_config
        sp_backend = pc.sp_backend if pc else None
        sp_size = pc.sp_size if pc else 1
        sp_handler = pc.sp_handler if pc else None

        if tp_size > 1:
            if not compare_versions("deepspeed", ">=", "0.16.4"):
                raise ImportError(
                    "Deepspeed TP requires deepspeed >= 0.16.4, Please update DeepSpeed via `pip install deepspeed -U`."
                )
            from torch.distributed.device_mesh import init_device_mesh

            self.state.ds_device_mesh = init_device_mesh(self.device.type, (tp_size,), mesh_dim_names=("tp",))

        result = [self._prepare_one(obj, first_pass=True) if isinstance(obj, DataLoader) else obj for obj in args]

        if not plugin.is_auto("train_micro_batch_size_per_gpu"):
            batch_size_per_device = plugin.get_value("train_micro_batch_size_per_gpu")
        elif any(isinstance(obj, DataLoader) for obj in args):
            batch_sizes = [obj.batch_size for obj in args if hasattr(obj, "batch_size")]
            if any(bs is None for bs in batch_sizes):
                raise ValueError(
                    "At least one of the dataloaders passed to `accelerate.prepare()` has `None` as batch size. "
                    "Please set an integer value in `train_micro_batch_size_per_gpu` in the deepspeed config file "
                    "or assign integer value to `AcceleratorState().deepspeed_plugin.deepspeed_config['train_micro_batch_size_per_gpu']`."
                )
            if self.split_batches:
                batch_sizes = [batch_size // self.num_processes for batch_size in batch_sizes]
            batch_size_per_device = min(batch_sizes) if plugin.is_train_batch_min else max(batch_sizes)
            if len(batch_sizes) > 1:
                logger.info(
                    "Since you passed both train and evaluation dataloader, `is_train_batch_min` (here "
                    f"{plugin.is_train_batch_min} will decide the `train_batch_size` ({batch_size_per_device})."
                )
        else:
            raise ValueError(
                "When using DeepSpeed, `accelerate.prepare()` requires you to pass at least one of training or evaluation dataloaders "
                "with `batch_size` attribute returning an integer value "
                "or alternatively set an integer value in `train_micro_batch_size_per_gpu` in the deepspeed config file "
                "or assign integer value to `AcceleratorState().deepspeed_plugin.deepspeed_config['train_micro_batch_size_per_gpu']`."
            )

        plugin.fill_match(
            "gradient_accumulation_steps",
            must_match=False,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
        )
        ds_accumulation_steps = plugin.get_value("gradient_accumulation_steps")
        if ds_accumulation_steps != self.gradient_accumulation_steps:
            logger.warning(
                f"Gradient accumulation steps mismatch: GradientAccumulationPlugin has {self.gradient_accumulation_steps}, "
                f"DeepSpeed config has {ds_accumulation_steps}. Using DeepSpeed's value."
            )
            self.gradient_accumulation_steps = ds_accumulation_steps

        config_kwargs = {
            "gradient_clipping": 1.0,
            "zero_optimization.stage3_gather_16bit_weights_on_model_save": False,
        }
        if batch_size_per_device is not None:
            config_kwargs["train_micro_batch_size_per_gpu"] = batch_size_per_device
            config_kwargs["train_batch_size"] = (
                batch_size_per_device * plugin.get_value("gradient_accumulation_steps") * self.num_processes // sp_size
            )

        def is_optimizer(obj):
            return isinstance(obj, (Optimizer, DummyOptim))

        def is_scheduler(obj):
            return (
                isinstance(obj, (LRScheduler, DummyScheduler))
                or type(obj).__name__ in deepspeed.runtime.lr_schedules.VALID_LR_SCHEDULES
            )

        model = optimizer = scheduler = None
        for obj in result:
            if isinstance(obj, Module):
                model = obj
            elif is_optimizer(obj):
                optimizer = obj
            elif is_scheduler(obj):
                scheduler = obj
        dummy_optimizer = isinstance(optimizer, DummyOptim)
        dummy_scheduler = isinstance(scheduler, DummyScheduler)

        if optimizer is not None:
            if "optimizer" in plugin.deepspeed_config and not dummy_optimizer:
                raise ValueError(
                    "You cannot specify an optimizer in the config file and in the code at the same time. "
                    "Please remove the optimizer from the config file or "
                    "create `accelerate.utils.DummyOptim` in the code."
                )
            if "optimizer" not in plugin.deepspeed_config and dummy_optimizer:
                raise ValueError("You cannot create a `DummyOptim` without specifying an optimizer in the config file.")
            if isinstance(optimizer, Optimizer):
                plugin.deepspeed_config["zero_allow_untested_optimizer"] = True

        if scheduler is not None:
            if "scheduler" in plugin.deepspeed_config and not dummy_scheduler:
                raise ValueError(
                    "You cannot specify a scheduler in the config file and in the code at the same time. "
                    "Please remove the scheduler from the config file or "
                    "create `accelerate.utils.DummyScheduler` in the code."
                )
            if "scheduler" not in plugin.deepspeed_config and dummy_scheduler and scheduler.lr_scheduler_callable is None:
                raise ValueError(
                    "Either specify a scheduler in the config file or "
                    "pass in the `lr_scheduler_callable` parameter when using `accelerate.utils.DummyScheduler`."
                )

        if optimizer is not None and scheduler is not None and dummy_optimizer and not dummy_scheduler:
            raise ValueError(
                "You can only specify `accelerate.utils.DummyScheduler` in the code when using "
                "`accelerate.utils.DummyOptim`."
            )

        if model is None:
            return tuple(result)

        if self.fp8_backend == FP8BackendType.TE:
            model = apply_fp8_autowrap(model, self.te_recipe_handler)

        plugin.set_moe_leaf_modules(model)

        hidden_size_auto_keys = [
            key
            for key in (
                "zero_optimization.reduce_bucket_size",
                "zero_optimization.stage3_prefetch_bucket_size",
                "zero_optimization.stage3_param_persistence_threshold",
            )
            if plugin.is_auto(key)
        ]
        if hidden_size_auto_keys:
            reasoning = (
                "therefore it's not possible to automatically fill out the following `auto` entries "
                f"in the DeepSpeed config file: {hidden_size_auto_keys}. You can fix that by replacing "
                "`auto` values for these keys with an integer value of your choice."
            )
            if not hasattr(model, "config"):
                raise ValueError("Can't find `model.config` entry, " + reasoning)
            if hasattr(model.config, "hidden_size"):
                hidden_size = model.config.hidden_size
            elif hasattr(model.config, "hidden_sizes"):
                hidden_size = max(model.config.hidden_sizes)
            else:
                raise ValueError(
                    "Can find neither `model.config.hidden_size` nor `model.config.hidden_sizes`, " + reasoning
                )
            config_kwargs.update(
                {
                    "zero_optimization.reduce_bucket_size": hidden_size * hidden_size,
                    "zero_optimization.stage3_prefetch_bucket_size": int(0.9 * hidden_size * hidden_size),
                    "zero_optimization.stage3_param_persistence_threshold": 10 * hidden_size,
                }
            )

        if dummy_optimizer:
            config_kwargs.update(
                {"optimizer.params.lr": optimizer.lr, "optimizer.params.weight_decay": optimizer.weight_decay}
            )
        if dummy_scheduler and scheduler.lr_scheduler_callable is None:
            max_lr = (
                getattr(scheduler.optimizer, "lr", None)
                if getattr(scheduler.optimizer, "defaults", None) is None
                else scheduler.optimizer.defaults["lr"]
            )
            config_kwargs.update(
                {
                    "scheduler.params.warmup_min_lr": 0,
                    "scheduler.params.warmup_max_lr": max_lr,
                    "scheduler.params.warmup_num_steps": max(1, scheduler.warmup_num_steps),
                }
            )
            if scheduler.total_num_steps is not None:
                config_kwargs["scheduler.params.total_num_steps"] = (
                    scheduler.total_num_steps
                    if self.split_batches
                    else math.ceil(scheduler.total_num_steps / self.num_processes)
                )

        plugin.deepspeed_config_process(must_match=False, **config_kwargs)
        self.deepspeed_config = ds_config = plugin.deepspeed_config

        if pc is not None and pc.sp_backend == "deepspeed" and pc.sp_size > 1:
            ds_config["train_batch_size"] = (
                ds_config["train_micro_batch_size_per_gpu"]
                * ds_config["gradient_accumulation_steps"]
                * pc.data_parallel_size
            )

        kwargs = dict(model=model, config_params=ds_config)
        if dummy_optimizer:
            kwargs["model_parameters"] = optimizer.params
            if dummy_scheduler and scheduler.lr_scheduler_callable is not None:
                kwargs["lr_scheduler"] = scheduler.lr_scheduler_callable
        elif optimizer is not None:
            if ds_config["zero_optimization"].get("offload_optimizer", {}).get(
                "device", "none"
            ) != "none" and ds_config.get("zero_force_ds_cpu_optimizer", True):
                if self.device.type == "hpu" and os.environ.get("PT_HPU_LAZY_MODE", "1") == "1":
                    raise ValueError(
                        "You can't use an Offload Optimizer with HPU in Lazy Mode. "
                        "Please set the environment variable `PT_HPU_LAZY_MODE` to `0`."
                    )
                optimizer = map_pytorch_optim_to_deepspeed(optimizer)
            kwargs["optimizer"] = optimizer
            if scheduler is not None and type(scheduler).__name__ in deepspeed.runtime.lr_schedules.VALID_LR_SCHEDULES:
                kwargs["lr_scheduler"] = scheduler

        if self.device.type == "hpu":
            os.environ["DEEPSPEED_USE_HPU"] = "true"

        if sp_size > 1:
            if sp_backend != "deepspeed":
                raise ValueError(
                    f"In order to use the configured {sp_size=} with DeepSpeed, you need to configure sp_backend='deepspeed', yet you configured it to be {sp_backend=}."
                )
            ver_min_required = "0.18.2"
            if not compare_versions("deepspeed", ">=", ver_min_required):
                raise ImportError(
                    f"Deepspeed ALST/Ulysses requires deepspeed>={ver_min_required}. Please update DeepSpeed via `pip install deepspeed -U`."
                )

            from deepspeed.runtime.sequence_parallel.ulysses_sp import (
                UlyssesSPAttentionHF,
                UlyssesSPDataLoaderAdapter,
            )

            if not hasattr(model, "config"):
                raise ValueError(
                    "UlyssesSPAttentionHF currently works with HF Transformers and expects the model object to have a config attribute but this model doesn't have one."
                )
            if not sp_handler.sp_allow_recurrent_layers:
                _refuse_recurrent_layers_under_sequence_parallelism(model)

            register_kwargs = {}
            if "disable_in_eval" in inspect.signature(UlyssesSPAttentionHF.register_with_transformers).parameters:
                register_kwargs["disable_in_eval"] = sp_handler.sp_disable_in_eval
            mpu = UlyssesSPAttentionHF.register_with_transformers(
                model_name_or_path=model,
                sequence_parallel_size=sp_size,
                seq_length=sp_handler.sp_seq_length,
                seq_length_is_variable=sp_handler.sp_seq_length_is_variable,
                core_attn_implementation=sp_handler.sp_attn_implementation,
                micro_batch_size=batch_size_per_device,
                **register_kwargs,
            )
            kwargs["mpu"] = mpu

            for i, obj in enumerate(result):
                if isinstance(obj, DataLoader):
                    result[i] = UlyssesSPDataLoaderAdapter(
                        obj,
                        sp_rank=mpu.get_sequence_parallel_rank(),
                        sp_group=mpu.get_sequence_parallel_group(),
                        sp_world_size=mpu.get_sequence_parallel_world_size(),
                        device=self.device,
                    )

        engine, optimizer, _, lr_scheduler = deepspeed.initialize(**kwargs)

        dynamo_plugin = self.state.dynamo_plugin
        if compare_versions("deepspeed", ">=", "0.14.4") and dynamo_plugin.backend != DynamoBackend.NO:
            compile_kwargs = dynamo_plugin.to_kwargs()
            if dynamo_plugin.use_regional_compilation:
                compile_regions_deepspeed(engine.module, **compile_kwargs)
            else:
                engine.compile(backend=compile_kwargs.pop("backend"), compile_kwargs=compile_kwargs)
        if optimizer is not None:
            optimizer = DeepSpeedOptimizerWrapper(optimizer)
        if scheduler is not None:
            if lr_scheduler is None:
                scheduler = AcceleratedScheduler(
                    scheduler,
                    optimizer,
                    step_with_optimizer=self.step_scheduler_with_optimizer,
                    split_batches=self.split_batches,
                )
            else:
                scheduler = DeepSpeedSchedulerWrapper(lr_scheduler, optimizer)

        for i, obj in enumerate(result):
            if isinstance(obj, Module):
                result[i] = engine
            elif is_optimizer(obj):
                result[i] = optimizer
            elif is_scheduler(obj):
                result[i] = scheduler

        if self.deepspeed_engine_wrapped is None:
            self.deepspeed_engine_wrapped = DeepSpeedEngineWrapper(engine)
        else:
            logger.warning(
                "A wrapped DeepSpeed engine reference is currently tied for this `Accelerator()` instance. "
                "If you want to call `accelerator.backward()` referencing a new model/engine, "
                "please create a separate `Accelerator()` instance and call `accelerator.prepare()` on it."
            )
        self._models.append(engine)
        if optimizer is not None:
            self._optimizers.append(optimizer)
        if scheduler is not None:
            self._schedulers.append(scheduler)
        return tuple(result)

    def deepspeed_ulysses_dl_adapter(self, dl, model):
        sp_size = self.parallelism_config.sp_size if self.parallelism_config else 1
        if sp_size == 1:
            return dl
        from deepspeed.runtime.sequence_parallel.ulysses_sp import UlyssesSPDataLoaderAdapter
        from deepspeed.utils import groups

        return UlyssesSPDataLoaderAdapter(
            dl,
            sp_rank=groups._get_sequence_parallel_rank(),
            sp_group=groups._get_sequence_parallel_group(),
            sp_world_size=groups._get_sequence_parallel_world_size(),
            device=model.device,
        )

    def _prepare_megatron_lm(self, *args):
        plugin = self.state.megatron_lm_plugin
        micro_batch_size = None
        if plugin.megatron_dataset_flag:
            for obj in args:
                if isinstance(obj, MegatronLMDummyDataLoader):
                    micro_batch_size = obj.dataset_args["micro_batch_size"]
                    break
        else:
            batch_sizes = [obj.batch_size for obj in args if hasattr(obj, "batch_size")]
            if len(batch_sizes) == 0:
                raise ValueError(
                    "You must specify a training or evaluation dataloader in `accelerate.prepare()` when using Megatron-LM."
                )
            micro_batch_size = min(batch_sizes) if plugin.is_train_batch_min else max(batch_sizes)
            if len(batch_sizes) > 1:
                logger.info(
                    "Since you passed both train and evaluation dataloader, `is_train_batch_min` (here "
                    f"{plugin.is_train_batch_min} will decide the `train_batch_size` ({micro_batch_size})."
                )
        if micro_batch_size is None:
            raise ValueError(
                "When you do not pass the dataloader parameter, the `data_parallel_size`, "
                "`micro_batch_size`, and `global_batch_size` megatron parameters will not be updated."
            )
        plugin.set_training_args(micro_batch_size, self.num_processes // (plugin.tp_degree * plugin.pp_degree))

        model = optimizer = scheduler = batch_data = None
        for obj in args:
            if isinstance(obj, DataLoader) and batch_data is None:
                batch_data = next(iter(obj))
            elif isinstance(obj, Module):
                model = obj
            elif isinstance(obj, Optimizer):
                optimizer = obj
            elif isinstance(obj, (LRScheduler, MegatronLMDummyScheduler)):
                scheduler = obj

        if model is not None:
            plugin.set_network_size_args(model, batch_data)
        if optimizer is not None:
            plugin.set_optimizer_type(optimizer)
        if scheduler is not None:
            if not isinstance(scheduler, MegatronLMDummyScheduler):
                raise ValueError(
                    "You can't use a custom scheduler with Megatron-LM. Please use the `accelerate.utils.MegatronLMDummyScheduler` instead."
                )
            plugin.set_scheduler_args(scheduler)

        megatron_lm_initialize(self, args_defaults=plugin.megatron_lm_default_args)
        model, optimizer, scheduler = megatron_lm_prepare_model_optimizer_scheduler(self)
        self.wait_for_everyone()

        counter = 0
        result = []
        for obj in args:
            if isinstance(obj, DataLoader):
                result.append(megatron_lm_prepare_data_loader(self, obj))
                counter += 1
            elif isinstance(obj, MegatronLMDummyDataLoader):
                if counter == 0:
                    obj.set_megatron_data_args()
                    dataloaders = megatron_lm_prepare_data_loader(self, obj)
                result.append(dataloaders[counter])
                counter += 1
            else:
                result.append(obj)

        if model is not None:
            model = MegatronEngine(self, model, optimizer, scheduler)
        if optimizer is not None:
            optimizer = MegatronLMOptimizerWrapper(optimizer)
        if scheduler is not None:
            scheduler = MegatronLMSchedulerWrapper(scheduler, optimizer)

        for i, obj in enumerate(result):
            if isinstance(obj, Module):
                result[i] = model
            elif isinstance(obj, Optimizer):
                result[i] = optimizer
            elif isinstance(obj, MegatronLMDummyScheduler):
                result[i] = scheduler

        if model is not None:
            self._models.append(model)
            if len(self._models) > 1:
                raise AssertionError(
                    "You can't use same `Accelerator()` instance with multiple models when using Megatron-LM"
                )
        if optimizer is not None:
            self._optimizers.append(optimizer)
        if scheduler is not None:
            self._schedulers.append(scheduler)
        return tuple(result)

    def _prepare_device_mesh(self):
        if self.distributed_type == DistributedType.DEEPSPEED and hasattr(self.state, "ds_device_mesh"):
            return self.state.ds_device_mesh
        return self.torch_device_mesh

    def _already_prepared(self, obj, container):
        if not getattr(obj, "_is_accelerate_prepared", False):
            return False
        if obj not in container:
            container.append(obj)
        return True

    def prepare_data_loader(
        self, data_loader: torch.utils.data.DataLoader, device_placement=None, slice_fn_for_dispatch=None
    ):
        if self._already_prepared(data_loader, self._dataloaders):
            return data_loader
        if device_placement is None:
            device_placement = self.device_placement if self.distributed_type != DistributedType.XLA else False

        prepared_data_loader = prepare_data_loader(
            data_loader,
            self.device,
            num_processes=self.num_processes,
            process_index=self.process_index,
            split_batches=self.split_batches,
            put_on_device=device_placement,
            rng_types=self.rng_types.copy(),
            dispatch_batches=self.dispatch_batches,
            even_batches=self.even_batches,
            slice_fn_for_dispatch=slice_fn_for_dispatch,
            use_seedable_sampler=self.use_seedable_sampler,
            data_seed=self.dataloader_config.data_seed,
            non_blocking=self.non_blocking,
            use_stateful_dataloader=self.use_stateful_dataloader,
            torch_device_mesh=self._prepare_device_mesh(),
        )
        self._dataloaders.append(prepared_data_loader)
        return prepared_data_loader

    def prepare_optimizer(self, optimizer: torch.optim.Optimizer, device_placement=None):
        if is_lomo_available():
            from lomo_optim import AdaLomo, Lomo

            self.has_lomo_optimizer |= isinstance(optimizer, (Lomo, AdaLomo))

        if self._already_prepared(optimizer, self._optimizers):
            return optimizer
        if device_placement is None:
            device_placement = self.device_placement
        optimizer = AcceleratedOptimizer(optimizer, device_placement=device_placement, scaler=self.scaler)
        self._optimizers.append(optimizer)
        return optimizer

    def prepare_scheduler(self, scheduler: LRScheduler):
        if self._already_prepared(scheduler, self._schedulers):
            return scheduler
        # Falls back on every prepared optimizer when the scheduler's own one was not prepared.
        optimizer = self._optimizers
        for opt in self._optimizers:
            if getattr(scheduler, "optimizer", None) == opt.optimizer:
                optimizer = opt
                break
        scheduler = AcceleratedScheduler(
            scheduler,
            optimizer,
            step_with_optimizer=self.step_scheduler_with_optimizer,
            split_batches=self.split_batches,
        )
        self._schedulers.append(scheduler)
        return scheduler

    def backward(self, loss, **kwargs):
        learning_rate = kwargs.get("learning_rate")

        if self.distributed_type == DistributedType.DEEPSPEED:
            # DeepSpeed divides by the accumulation steps itself.
            self.deepspeed_engine_wrapped.backward(loss, sync_gradients=self.sync_gradients, **kwargs)
            return
        loss = loss / self.gradient_accumulation_steps
        if self.distributed_type == DistributedType.MEGATRON_LM:
            return
        if self.scaler is not None:
            self.scaler.scale(loss).backward(**kwargs)
        elif learning_rate is not None and self.has_lomo_optimizer:
            self.lomo_backward(loss, learning_rate)
        else:
            loss.backward(**kwargs)

    def set_trigger(self):
        self.flag_tensor = torch.tensor(1, device=self.device)

    def check_trigger(self):
        if self.flag_tensor is None:
            self.flag_tensor = torch.tensor(0, device=self.device)
        if self.reduce(self.flag_tensor).item() >= 1:
            self.flag_tensor = torch.tensor(0, device=self.device)
            return True
        return False

    def unscale_gradients(self, optimizer=None):
        if self.native_amp and self.mixed_precision == "fp16":
            if optimizer is None:
                optimizer = self._optimizers
            elif not isinstance(optimizer, (tuple, list)):
                optimizer = [optimizer]
            for opt in optimizer:
                while isinstance(opt, AcceleratedOptimizer):
                    opt = opt.optimizer
                self.scaler.unscale_(opt)

    def _clip_grad_norm_dtensor_aware(self, parameters, max_norm, norm_type=2, foreach=None):
        norm_type = float(norm_type)
        if not torch.distributed.is_available():
            return torch.nn.utils.clip_grad_norm_(parameters, max_norm, norm_type=norm_type, foreach=foreach)

        from torch.distributed.tensor import DTensor
        from torch.nn.utils import clip_grads_with_norm_, get_total_norm

        # Gradients on different device meshes cannot be stacked, so each mesh gets its own partial norm.
        params_by_mesh = defaultdict(list)
        for param in parameters:
            if param.grad is not None:
                params_by_mesh[param.grad.device_mesh if isinstance(param.grad, DTensor) else None].append(param)
        if norm_type == 0:
            norms = [torch.linalg.vector_norm(p.grad, 0) for params in params_by_mesh.values() for p in params]
        else:
            norms = [
                get_total_norm([p.grad for p in params], norm_type, foreach=foreach)
                for params in params_by_mesh.values()
            ]
        norms = (
            torch.stack([n.full_tensor() if isinstance(n, DTensor) else n for n in norms]) if norms else torch.zeros(1)
        )
        total_norm = torch.linalg.vector_norm(norms, norm_type)
        if max_norm != float("inf"):
            for params in params_by_mesh.values():
                clip_grads_with_norm_(params, max_norm, total_norm, foreach)
        return total_norm

    def _model_owning(self, parameters):
        return next((model for model in self._models if parameters == list(model.parameters())), None)

    def clip_grad_norm_(self, parameters, max_norm, norm_type=2):
        if self.distributed_type == DistributedType.FSDP:
            self.unscale_gradients()
            parameters = list(parameters)
            model = self._model_owning(parameters)
            if model is not None:
                if self.is_fsdp2:
                    return self._clip_grad_norm_dtensor_aware(parameters, max_norm, norm_type=norm_type)
                return model.clip_grad_norm_(max_norm, norm_type)
        elif self.distributed_type == DistributedType.DEEPSPEED:
            # DeepSpeed clips in its own optimizer step; only the norm can be reported.
            if self.deepspeed_engine_wrapped is not None:
                return self.deepspeed_engine_wrapped.get_global_grad_norm()
            return None
        elif self.distributed_type == DistributedType.XLA:
            for acc_opt in self._optimizers:
                if not acc_opt.gradient_state.is_xla_gradients_synced:
                    opt = acc_opt
                    while isinstance(opt, AcceleratedOptimizer):
                        opt = opt.optimizer
                    gradients = xm._fetch_gradients(opt)
                    xm.all_reduce("sum", gradients, scale=1.0 / self.num_processes)
                    acc_opt.gradient_state.is_xla_gradients_synced = True
            if _env_flag("ACCELERATE_USE_FSDP"):
                self.unscale_gradients()
                parameters = list(parameters)
                model = self._model_owning(parameters)
                if model is not None:
                    return model.clip_grad_norm_(max_norm, norm_type)
        self.unscale_gradients()
        return self._clip_grad_norm_dtensor_aware(list(parameters), max_norm, norm_type=norm_type)

    def clip_grad_value_(self, parameters, clip_value):
        if self.distributed_type == DistributedType.DEEPSPEED or (
            self.distributed_type == DistributedType.FSDP and not self.is_fsdp2
        ):
            raise Exception("DeepSpeed and FSDP1 do not support `clip_grad_value_`. Use `clip_grad_norm_` instead.")
        self.unscale_gradients()
        torch.nn.utils.clip_grad_value_(parameters, clip_value)

    def gather(self, tensor):
        return gather(tensor)

    def gather_for_metrics(self, input_data, use_gather_object=False):
        try:
            recursively_apply(lambda x: x, input_data, error_on_other_type=True)
        except TypeError:
            use_gather_object = True

        data = gather_object(input_data) if use_gather_object else self.gather(input_data)

        try:
            if self.gradient_state.end_of_dataloader:
                remainder = self.gradient_state.remainder
                if remainder == -1:
                    logger.info(
                        "The used dataset had no length, returning gathered tensors. You should drop the remainder yourself."
                    )
                elif remainder > 0:
                    # The last batch was completed with samples from the start of the dataset: drop them.
                    if use_gather_object:
                        return data[:remainder]
                    return recursively_apply(lambda tensor: tensor[:remainder], data)
        except Exception:
            pass
        return data

    def reduce(self, tensor, reduction="sum", scale=1.0):
        return reduce(tensor, reduction, scale)

    def pad_across_processes(self, tensor, dim=0, pad_index=0, pad_first=False):
        return pad_across_processes(tensor, dim=dim, pad_index=pad_index, pad_first=pad_first)

    def unwrap_model(self, model, keep_fp32_wrapper: bool = True, keep_torch_compile: bool = True):
        return extract_model_from_parallel(model, keep_fp32_wrapper, keep_torch_compile)

    def wait_for_everyone(self):
        wait_for_everyone()

    @on_main_process
    def init_trackers(self, project_name: str, config: dict | None = None, init_kwargs: dict | None = None):
        init_kwargs = init_kwargs or {}
        for tracker in self.log_with:
            if issubclass(type(tracker), GeneralTracker):
                self.trackers.append(tracker)
                continue
            tracker_class = LOGGER_TYPE_TO_CLASS[str(tracker)]
            positional = (project_name, self.logging_dir) if tracker_class.requires_logging_directory else (project_name,)
            self.trackers.append(tracker_class(*positional, **init_kwargs.get(str(tracker), {})))

        for tracker in self.trackers:
            tracker.start()

        if config is not None:
            for tracker in self.trackers:
                tracker.store_init_configuration(config)

    def get_tracker(self, name: str, unwrap: bool = False):
        if len(self.trackers) > 0:
            for tracker in self.trackers:
                if tracker.name == name:
                    return tracker.tracker if unwrap else tracker
            raise ValueError(f"{name} is not an available tracker stored inside the `Accelerator`.")
        # Lets code call tracker methods on every process although trackers only exist on the main one.
        return GeneralTracker(_blank=True)

    @on_main_process
    def log(self, values: dict, step: int | None = None, log_kwargs: dict | None = None):
        log_kwargs = log_kwargs or {}
        for tracker in self.trackers:
            tracker.log(values, step=step, **log_kwargs.get(tracker.name, {}))

    def end_training(self):
        for tracker in self.trackers:
            tracker.finish()
        self.state.destroy_process_group()

    def save(self, obj, f, safe_serialization=False):
        save(
            obj,
            f,
            save_on_each_node=self.project_configuration.save_on_each_node,
            safe_serialization=safe_serialization,
        )

    def save_model(
        self,
        model: torch.nn.Module,
        save_directory: Union[str, os.PathLike],
        max_shard_size: Union[int, str] = "10GB",
        safe_serialization: bool = True,
    ):
        if os.path.isfile(save_directory):
            logger.error(f"Provided path ({save_directory}) should be a directory, not a file")
            return

        if any(has_offloaded_params(module) for module in model.modules()):
            state_dict = get_state_dict_offloaded_model(model)
        else:
            if any(param.device == torch.device("meta") for param in model.parameters()):
                raise RuntimeError("You can't save the model since some parameters are on the meta device.")
            state_dict = self.get_state_dict(model)

        # FSDP gives a state dict on rank 0 only.
        if state_dict is None:
            return
        os.makedirs(save_directory, exist_ok=True)

        if safe_serialization:
            state_dict = clean_state_dict_for_safetensors(state_dict)
        weights_name = SAFE_WEIGHTS_NAME if safe_serialization else WEIGHTS_NAME
        filename_pattern = SAFE_WEIGHTS_PATTERN_NAME if safe_serialization else WEIGHTS_PATTERN_NAME

        from huggingface_hub import split_torch_state_dict_into_shards

        state_dict_split = split_torch_state_dict_into_shards(
            state_dict, filename_pattern=filename_pattern, max_shard_size=max_shard_size
        )

        # Shards of an earlier save that this one does not overwrite would otherwise be loaded again.
        shard_name = re.compile(r"(.*?)-\d{5}-of-\d{5}")
        for filename in os.listdir(save_directory):
            full_filename = os.path.join(save_directory, filename)
            if (
                filename.startswith(weights_name.replace(".bin", ""))
                and os.path.isfile(full_filename)
                and filename not in state_dict_split.filename_to_tensors.keys()
                and shard_name.fullmatch(filename.replace(".bin", "")) is not None
                and PartialState().is_main_process
            ):
                os.remove(full_filename)

        for filename, tensors in state_dict_split.filename_to_tensors.items():
            shard = {tensor: state_dict[tensor] for tensor in tensors}
            self.save(shard, os.path.join(save_directory, filename), safe_serialization=safe_serialization)

        if state_dict_split.is_sharded:
            index = {
                "metadata": state_dict_split.metadata,
                "weight_map": state_dict_split.tensor_to_filename,
            }
            save_index_file = os.path.join(
                save_directory, SAFE_WEIGHTS_INDEX_NAME if safe_serialization else WEIGHTS_INDEX_NAME
            )
            with open(save_index_file, "w", encoding="utf-8") as f:
                f.write(json.dumps(index, indent=2, sort_keys=True) + "\n")
            logger.info(
                f"The model is bigger than the maximum size per checkpoint ({max_shard_size}) and is going to be "
                f"split in {len(state_dict_split.filename_to_tensors)} checkpoint shards. You can find where each parameters has been saved in the "
                f"index located at {save_index_file}."
            )
        else:
            path_to_weights = os.path.join(save_directory, WEIGHTS_NAME)
            logger.info(f"Model weights saved in {path_to_weights}")

    def register_save_state_pre_hook(self, hook: Callable[..., None]) -> hooks.RemovableHandle:
        handle = hooks.RemovableHandle(self._save_model_state_pre_hook)
        self._save_model_state_pre_hook[handle.id] = hook
        return handle

    def _checkpoint_backend_objects(self, directory, saving, **kwargs):
        # FSDP, DeepSpeed and Megatron-LM save and load their own models (and more) here. Returns what is left
        # to the generic checkpoint functions: models, optimizers, schedulers.
        verb, done = ("Saving", "saved to output") if saving else ("Loading", "loaded from input")
        kind = self.distributed_type
        models = []
        for i, model in enumerate(self._models):
            if kind == DistributedType.FSDP:
                logger.info(f"{verb} FSDP model")
                (save_fsdp_model if saving else load_fsdp_model)(self.state.fsdp_plugin, self, model, directory, i)
                logger.info(f"FSDP Model {done} dir {directory}")
            elif kind == DistributedType.DEEPSPEED:
                logger.info(f"{verb} DeepSpeed Model and Optimizer")
                ckpt_id = f"{MODEL_NAME}" if i == 0 else f"{MODEL_NAME}_{i}"
                (model.save_checkpoint if saving else model.load_checkpoint)(directory, ckpt_id, **kwargs)
                logger.info(f"DeepSpeed Model and Optimizer {done} dir {os.path.join(directory, ckpt_id)}")
            elif kind == DistributedType.MEGATRON_LM:
                logger.info(f"{verb} Megatron-LM Model, Optimizer and Scheduler")
                (model.save_checkpoint if saving else model.load_checkpoint)(directory)
                logger.info(f"Megatron-LM Model , Optimizer and Scheduler {done} dir {directory}")
            else:
                models.append(model)

        optimizers, schedulers = [], []
        if kind == DistributedType.FSDP:
            for i, opt in enumerate(self._optimizers):
                logger.info(f"{verb} FSDP Optimizer")
                (save_fsdp_optimizer if saving else load_fsdp_optimizer)(
                    self.state.fsdp_plugin, self, opt, self._models[i], directory, i
                )
                logger.info(f"FSDP Optimizer {done} dir {directory}")
        elif kind not in _NO_DS_OR_MEGATRON:
            optimizers = self._optimizers

        if kind == DistributedType.DEEPSPEED:
            schedulers = [s for s in self._schedulers if not isinstance(s, DeepSpeedSchedulerWrapper)]
        elif kind != DistributedType.MEGATRON_LM:
            schedulers = self._schedulers
        return models, optimizers, schedulers

    def save_state(self, output_dir: str | None = None, safe_serialization: bool = True, **save_model_func_kwargs):
        config = self.project_configuration
        if config.automatic_checkpoint_naming:
            output_dir = os.path.join(self.project_dir, "checkpoints")
        os.makedirs(output_dir, exist_ok=True)
        if config.automatic_checkpoint_naming:
            folders = [os.path.join(output_dir, folder) for folder in os.listdir(output_dir)]
            if config.total_limit is not None and len(folders) + 1 > config.total_limit and self.is_main_process:
                excess = len(folders) + 1 - config.total_limit
                folders.sort(key=_checkpoint_number)
                logger.warning(f"Deleting {excess} checkpoints to make room for new checkpoint.")
                for folder in folders[:excess]:
                    shutil.rmtree(folder)
            output_dir = os.path.join(output_dir, f"checkpoint_{self.save_iteration}")
            if os.path.exists(output_dir):
                raise ValueError(
                    f"Checkpoint directory {output_dir} ({self.save_iteration}) already exists. Please manually override `self.save_iteration` with what iteration to start with."
                )
            self.wait_for_everyone()
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Saving current state to {output_dir}")

        if self.distributed_type == DistributedType.XLA:
            xm.mark_step()

        models, optimizers, schedulers = self._checkpoint_backend_objects(output_dir, True, **save_model_func_kwargs)
        weights = [self.get_state_dict(model, unwrap=False) for model in models]

        for hook in self._save_model_state_pre_hook.values():
            hook(self._models, weights, output_dir)

        save_location = save_accelerator_state(
            output_dir,
            weights,
            optimizers,
            schedulers,
            self._dataloaders,
            self.state.process_index,
            self.step,
            self.scaler,
            save_on_each_node=config.save_on_each_node,
            safe_serialization=safe_serialization,
        )
        for i, obj in enumerate(self._custom_objects):
            save_custom_state(obj, output_dir, i, save_on_each_node=config.save_on_each_node)
        config.iteration += 1
        return save_location

    def register_load_state_pre_hook(self, hook: Callable[..., None]) -> hooks.RemovableHandle:
        handle = hooks.RemovableHandle(self._load_model_state_pre_hook)
        self._load_model_state_pre_hook[handle.id] = hook
        return handle

    def load_state(self, input_dir: str | None = None, load_kwargs: dict | None = None, **load_model_func_kwargs):
        if input_dir is not None:
            input_dir = os.path.expanduser(input_dir)
            if not os.path.isdir(input_dir):
                raise ValueError(f"Tried to find {input_dir} but folder does not exist")
        elif self.project_configuration.automatic_checkpoint_naming:
            input_dir = os.path.join(self.project_dir, "checkpoints")
            folders = [os.path.join(input_dir, folder) for folder in os.listdir(input_dir)]
            folders.sort(key=_checkpoint_number)
            input_dir = folders[-1]
        else:
            raise ValueError("No input_dir provided and automatic checkpoint naming is disabled.")
        logger.info(f"Loading states from {input_dir}")

        models, optimizers, schedulers = self._checkpoint_backend_objects(input_dir, False, **load_model_func_kwargs)

        for hook in self._load_model_state_pre_hook.values():
            hook(models, input_dir)

        map_location = load_model_func_kwargs.pop("map_location", None)
        if map_location is None:
            if self.num_processes > 1 and self.multi_device and self.distributed_type != DistributedType.MULTI_XPU:
                map_location = "on_device"
            else:
                map_location = "cpu"

        override_attributes = load_accelerator_state(
            input_dir,
            models,
            optimizers,
            schedulers,
            self._dataloaders,
            self.state.process_index,
            self.scaler,
            map_location,
            load_kwargs,
            **load_model_func_kwargs,
        )
        if "step" in override_attributes:
            self.step = override_attributes["step"]
        custom_checkpoints = [
            f for f in os.listdir(input_dir) if re.search(r"^custom_checkpoint_\d+\.pkl$", f) is not None
        ]
        if len(custom_checkpoints) != len(self._custom_objects):
            raise RuntimeError(
                f"Number of custom checkpoints in folder {input_dir} does not match the number of registered objects:"
                f"\n\tFound checkpoints: {len(custom_checkpoints)}"
                f"\n\tRegistered objects: {len(self._custom_objects)}\n"
                "Please make sure to only load checkpoints from folders that were created with the same set of registered objects,"
                "or avoid using `custom_checkpoint` in the filename for files in that same directory and load them in manually."
            )
        logger.info(f"Loading in {len(custom_checkpoints)} custom states")
        for index, obj in enumerate(self._custom_objects):
            load_custom_state(obj, input_dir, index)

    def free_memory(self, *objects):
        if hasattr(self, "deepspeed_engine_wrapped"):
            if self.deepspeed_engine_wrapped is not None:
                self.deepspeed_engine_wrapped.engine.destroy()
            self.deepspeed_engine_wrapped = None
        objects = release_memory(*objects)
        self._schedulers = []
        self._optimizers = []
        self._models = []
        self._dataloaders = []
        self.step = 0
        return objects

    def clear(self, *objects):
        return self.free_memory(*objects)

    def _get_named_parameters(self, *args, drop_refs=False):
        # With `drop_refs` the values are parameter ids, so that the dict keeps no parameter alive.
        named_parameters = {}
        models = [obj for obj in args if isinstance(obj, Module)]
        for index, model in enumerate(models):
            model = extract_model_from_parallel(model, keep_torch_compile=False)
            for name, param in model.named_parameters(prefix=str(index) if len(models) > 1 else ""):
                named_parameters[name] = _get_parameter_id(param) if drop_refs else param
        return named_parameters

    def _get_devices(self, *args):
        model_device = None
        optimizer_device = None
        for obj in args:
            if isinstance(obj, Module):
                for param in obj.parameters():
                    model_device = param.device
                    break
            if isinstance(obj, Optimizer):
                for param_group in obj.param_groups:
                    if len(param_group["params"]) > 0:
                        optimizer_device = param_group["params"][0].device
                        break
        return (model_device, optimizer_device)

    def get_state_dict(self, model, unwrap=True):
        if self.distributed_type == DistributedType.DEEPSPEED:
            zero3_sharding = self.deepspeed_config["zero_optimization"]["stage"] == 3
            tp_sharding = self.deepspeed_config.get("tensor_parallel", {}).get("autotp_size", 0) > 1
            if not (zero3_sharding or tp_sharding):
                from deepspeed.checkpoint.utils import clone_tensors_for_torch_save

                return clone_tensors_for_torch_save(self.unwrap_model(model).state_dict())
            if not model.zero_gather_16bit_weights_on_model_save():
                raise ValueError(
                    "Cannot get 16bit model weights because `stage3_gather_16bit_weights_on_model_save` in DeepSpeed config is False. "
                    "To save the model weights in 16bit, set `stage3_gather_16bit_weights_on_model_save` to True in DeepSpeed config file or "
                    "set `zero3_save_16bit_model` to True when using `accelerate config`. "
                    "To save the full checkpoint, run `model.save_checkpoint(save_dir)` and use `zero_to_fp32.py` to recover weights."
                )
            ver_min_required = "0.16.4"
            if tp_sharding and not compare_versions("deepspeed", ">=", ver_min_required):
                raise ImportError(
                    f"Deepspeed TP requires deepspeed>={ver_min_required}. Please update DeepSpeed via `pip install deepspeed -U`."
                )
            if tp_sharding:
                return model._consolidated_16bit_state_dict()
            return model._zero3_consolidated_16bit_state_dict()
        if self.is_fsdp2:
            from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

            options = StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, cpu_offload=True)
            return get_model_state_dict(model, options=options)
        if self.distributed_type == DistributedType.FSDP:
            from torch.distributed.fsdp import FullStateDictConfig, StateDictType
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

            full_state_dict_config = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, full_state_dict_config):
                return model.state_dict()
        if unwrap:
            model = self.unwrap_model(model)
        return model.state_dict()

    def register_for_checkpointing(self, *objects):
        invalid_objects = [
            obj for obj in objects if not hasattr(obj, "state_dict") or not hasattr(obj, "load_state_dict")
        ]
        if invalid_objects:
            err = "All `objects` must include a `state_dict` and `load_state_dict` function to be stored. The following inputs are invalid:"
            for index, obj in enumerate(invalid_objects):
                err += f"\n\t- Item at index {index}, `{get_pretty_name(obj)}`"
            raise ValueError(err)
        self._custom_objects.extend(objects)

    @contextmanager
    def maybe_context_parallel(
        self,
        buffers: list[torch.Tensor] | None = None,
        buffer_seq_dims: list[int] | None = None,
        no_restore_buffers: set[torch.Tensor] | None = None,
    ):
        config = self.parallelism_config
        if config and config.cp_backend == "torch" and config.cp_enabled:
            with self._cp_context(
                buffers=buffers, buffer_seq_dims=buffer_seq_dims, no_restore_buffers=no_restore_buffers
            ):
                yield
        else:
            logger.warning_once(
                "Context parallel training is not enabled. This context manager will have no effect. "
                "To enable it, set `parallelism_config.cp_size` > 1 in the `Accelerator` constructor."
            )
            yield

    @contextmanager
    def autocast(self, autocast_handler: AutocastKwargs = None):
        if autocast_handler is None:
            autocast_handler = self.autocast_handler
        with get_mixed_precision_context_manager(self.native_amp, autocast_handler):
            yield

    @contextmanager
    def profile(self, profile_handler: ProfileKwargs | None = None):
        profile_handler = profile_handler or self.profile_handler or ProfileKwargs()

        with profile_handler.build() as profiler:
            yield profiler

        if profile_handler.output_trace_dir is None:
            return

        os.makedirs(profile_handler.output_trace_dir, exist_ok=True)
        profiler.export_chrome_trace(
            os.path.join(profile_handler.output_trace_dir, PROFILE_PATTERN_NAME.format(suffix=self.process_index))
        )
        self.wait_for_everyone()

    @property
    def optimizer_step_was_skipped(self):
        return any(optimizer.step_was_skipped for optimizer in self._optimizers)

    def skip_first_batches(self, dataloader, num_batches: int = 0):
        return skip_first_batches(dataloader, num_batches=num_batches)

    def __deepcopy__(self, memo):
        logger.info("Deep copying the `Accelerator` object, note that this will point to the same original object.")
        return self

    def verify_device_map(self, model: torch.nn.Module) -> bool:
        return any(hasattr(m, "hf_device_map") and len(m.hf_device_map) > 1 for m in model.modules())

    def lomo_backward(self, loss: torch.Tensor, learning_rate: float) -> None:
        if is_lomo_available():
            from lomo_optim import AdaLomo, Lomo

        if learning_rate is None:
            raise ValueError("A learning rate must be passed in order to call backward pass with LOMO optimizers.")

        backward_called = False
        for optimizer in self._optimizers:
            if isinstance(optimizer.optimizer, (Lomo, AdaLomo)):
                optimizer.optimizer.fused_backward(loss, learning_rate)
                backward_called = True

        if not backward_called:
            raise ValueError(
                "Backward pass not properly called on LOMO optimizers. Are you sure you passed a LOMO optimizer in accelerator.prepare()?"
            )

    @property
    def fp8_backend(self) -> FP8BackendType:
        if self.has_fp8_handler:
            if self.ao_recipe_handler is not None:
                return FP8BackendType.AO
            if self.te_recipe_handler is not None:
                return FP8BackendType.TE
        return FP8BackendType(parse_choice_from_env("ACCELERATE_FP8_BACKEND", "NO"))
