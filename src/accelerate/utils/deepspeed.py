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
import base64
import json
import os
from copy import deepcopy

from torch import optim

from ..optimizer import AcceleratedOptimizer
from ..scheduler import AcceleratedScheduler
from .dataclasses import DistributedType
from .imports import is_bnb_available
from .versions import compare_versions


def _is_32bit(optimizer):
    try:
        return optimizer.optim_bits == 32
    except AttributeError:
        return optimizer.args.optim_bits == 32


def map_pytorch_optim_to_deepspeed(optimizer):
    """The DeepSpeed CPU optimizer (for ZeRO offload) that matches a torch or 32-bit bitsandbytes `optimizer`."""
    defaults = {k: v for k, v in optimizer.defaults.items() if k in ["lr", "weight_decay"]}

    from deepspeed.ops.adam import DeepSpeedCPUAdam

    optimizer_class = DeepSpeedCPUAdam

    if compare_versions("deepspeed", ">=", "0.3.1"):
        defaults["adamw_mode"] = False
        is_adaw = isinstance(optimizer, optim.AdamW)

        if is_bnb_available() and not is_adaw:
            import bitsandbytes.optim as bnb_opt

            is_adaw = isinstance(optimizer, (bnb_opt.AdamW, bnb_opt.AdamW32bit)) and _is_32bit(optimizer)

        if is_adaw:
            defaults["adamw_mode"] = True

    if compare_versions("deepspeed", ">=", "0.5.5"):
        is_ada = isinstance(optimizer, optim.Adagrad)
        if is_bnb_available() and not is_ada:
            import bitsandbytes.optim as bnb_opt

            if isinstance(optimizer, (bnb_opt.Adagrad, bnb_opt.Adagrad32bit)):
                is_ada = _is_32bit(optimizer)
        if is_ada:
            from deepspeed.ops.adagrad import DeepSpeedCPUAdagrad

            optimizer_class = DeepSpeedCPUAdagrad

    if is_bnb_available(min_version="0.38.0") and compare_versions("deepspeed", ">=", "0.11.0"):
        from bitsandbytes.optim import Lion, Lion32bit

        if isinstance(optimizer, (Lion, Lion32bit)) and _is_32bit(optimizer):
            from deepspeed.ops.lion import DeepSpeedCPULion

            optimizer_class = DeepSpeedCPULion

    return optimizer_class(optimizer.param_groups, **defaults)


def get_active_deepspeed_plugin(state):
    if state.distributed_type != DistributedType.DEEPSPEED:
        raise ValueError(
            "Couldn't retrieve the active `DeepSpeedPlugin` as none were enabled. "
            "Please make sure that either `Accelerator` is configured for `deepspeed` "
            "or make sure that the desired `DeepSpeedPlugin` has been enabled (`AcceleratorState().select_deepspeed_plugin(name)`) "
            "before calling this function."
        )
    if not isinstance(state.deepspeed_plugins, dict):
        return state.deepspeed_plugins
    return next(plugin for plugin in state.deepspeed_plugins.values() if plugin.selected)


class HfDeepSpeedConfig:
    """A DeepSpeed configuration given as dict, path of a JSON file, JSON string or base64 encoded JSON string.
    Keys are dotted paths such as `zero_optimization.stage`."""

    def __init__(self, config_file_or_dict):
        if isinstance(config_file_or_dict, dict):
            # the caller may go on changing its own dict
            config = deepcopy(config_file_or_dict)
        elif os.path.exists(config_file_or_dict):
            with open(config_file_or_dict, encoding="utf-8") as f:
                config = json.load(f)
        else:
            try:
                try:
                    config = json.loads(config_file_or_dict)
                except json.JSONDecodeError:
                    config = json.loads(base64.urlsafe_b64decode(config_file_or_dict).decode("utf-8"))
            except (UnicodeDecodeError, AttributeError, ValueError):
                raise ValueError(
                    f"Expected a string path to an existing deepspeed config, or a dictionary, or a base64 encoded string. Received: {config_file_or_dict}"
                )

        self.config = config
        self.set_stage_and_offload()

    def set_stage_and_offload(self):
        self._stage = self.get_value("zero_optimization.stage", -1)
        offload_devices = {
            self.get_value("zero_optimization.offload_optimizer.device"),
            self.get_value("zero_optimization.offload_param.device"),
        }
        self._offload = (self.is_zero2() or self.is_zero3()) and bool(offload_devices & {"cpu", "nvme"})

    def find_config_node(self, ds_key_long):
        *nodes, ds_key = ds_key_long.split(".")
        config = self.config
        for node in nodes:
            config = config.get(node)
            if config is None:
                break
        return config, ds_key

    def get_value(self, ds_key_long, default=None):
        config, ds_key = self.find_config_node(ds_key_long)
        return default if config is None else config.get(ds_key, default)

    def del_config_sub_tree(self, ds_key_long, must_exist=False):
        config = self.config
        for node in ds_key_long.split("."):
            parent_config = config
            config = config.get(node)
            if config is None:
                if must_exist:
                    raise ValueError(f"Can't find {ds_key_long} entry in the config: {self.config}")
                return

        if parent_config is not None:
            parent_config.pop(node)

    def is_true(self, ds_key_long):
        return bool(self.get_value(ds_key_long))

    def is_false(self, ds_key_long):
        value = self.get_value(ds_key_long)
        return False if value is None else not bool(value)

    def is_zero2(self):
        return self._stage == 2

    def is_zero3(self):
        return self._stage == 3

    def is_offload(self):
        return self._offload


class DeepSpeedEngineWrapper:
    def __init__(self, engine):
        self.engine = engine

    def backward(self, loss, sync_gradients=True, **kwargs):
        # The engine only steps (optimizer, scheduler and zero_grad together) at the accumulation boundary.
        self.engine.set_gradient_accumulation_boundary(is_boundary=sync_gradients)
        self.engine.backward(loss, **kwargs)
        if sync_gradients:
            self.engine.step()

    def get_global_grad_norm(self):
        grad_norm = self.engine.get_global_grad_norm()
        return grad_norm.item() if hasattr(grad_norm, "item") else grad_norm


class DeepSpeedOptimizerWrapper(AcceleratedOptimizer):
    """No-op step and zero_grad: `DeepSpeedEngineWrapper.backward` does both."""

    def __init__(self, optimizer):
        super().__init__(optimizer, device_placement=False, scaler=None)
        self.__has_overflow__ = hasattr(self.optimizer, "overflow")

    def zero_grad(self, set_to_none=None):
        pass

    def step(self):
        pass

    @property
    def step_was_skipped(self):
        return self.optimizer.overflow if self.__has_overflow__ else False


class DeepSpeedSchedulerWrapper(AcceleratedScheduler):
    def __init__(self, scheduler, optimizers):
        super().__init__(scheduler, optimizers)

    def step(self):
        pass


class DummyOptim:
    """Placeholder for the optimizer that the DeepSpeed config file defines."""

    def __init__(self, params, lr=0.001, weight_decay=0, **kwargs):
        self.params = params
        self.lr = lr
        self.weight_decay = weight_decay
        self.kwargs = kwargs


class DummyScheduler:
    """Placeholder for the scheduler that the DeepSpeed config file defines."""

    def __init__(self, optimizer, total_num_steps=None, warmup_num_steps=0, lr_scheduler_callable=None, **kwargs):
        self.optimizer = optimizer
        self.total_num_steps = total_num_steps
        self.warmup_num_steps = warmup_num_steps
        self.lr_scheduler_callable = lr_scheduler_callable
        self.kwargs = kwargs
