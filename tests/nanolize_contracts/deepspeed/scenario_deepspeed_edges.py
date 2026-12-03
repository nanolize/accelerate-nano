# Copyright 2026 The HuggingFace Team. All rights reserved.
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
"""Edge inputs and call sequences of the DeepSpeed wrappers, the dummy optimizer and scheduler, and plugin lookup."""

import torch

from accelerate import Accelerator, PartialState
from accelerate.utils.deepspeed import (
    DeepSpeedEngineWrapper,
    DeepSpeedOptimizerWrapper,
    DeepSpeedSchedulerWrapper,
    DummyOptim,
    DummyScheduler,
    get_active_deepspeed_plugin,
)


class RecordingEngine:
    """An engine with the four methods of a DeepSpeed engine that the wrapper drives; it records every call."""

    def __init__(self, grad_norm=None, fail_in=None):
        self.calls = []
        self.grad_norm = grad_norm
        self.fail_in = fail_in

    def set_gradient_accumulation_boundary(self, is_boundary):
        self.calls.append(["boundary", is_boundary])

    def backward(self, loss, **kwargs):
        self.calls.append(["backward", float(loss), sorted(kwargs.items())])
        if self.fail_in == "backward":
            raise RuntimeError("engine backward failed")

    def step(self):
        self.calls.append(["step"])
        if self.fail_in == "step":
            raise RuntimeError("engine step failed")

    def get_global_grad_norm(self):
        self.calls.append(["grad_norm"])
        return self.grad_norm


class OverflowSGD(torch.optim.SGD):
    """An optimizer that reports an overflow the way DeepSpeed's mixed precision optimizers do."""

    def __init__(self, params, flags):
        super().__init__(params, lr=0.1)
        self.flags = flags

    @property
    def overflow(self):
        return self.flags[0]


def make_parameter():
    parameter = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    parameter.grad = torch.tensor([0.5, -1.0])
    return parameter


def scenario_backward_three_micro_batches_sync_on_last():
    engine = RecordingEngine()
    wrapper = DeepSpeedEngineWrapper(engine)
    wrapper.backward(torch.tensor(1.0), sync_gradients=False)
    wrapper.backward(torch.tensor(2.0), sync_gradients=False)
    wrapper.backward(torch.tensor(3.0), sync_gradients=True)
    return engine.calls


def scenario_backward_sync_every_call_twice():
    engine = RecordingEngine()
    wrapper = DeepSpeedEngineWrapper(engine)
    wrapper.backward(torch.tensor(1.0))
    wrapper.backward(torch.tensor(2.0))
    return engine.calls


def scenario_backward_with_retain_graph_and_no_sync():
    engine = RecordingEngine()
    wrapper = DeepSpeedEngineWrapper(engine)
    wrapper.backward(torch.tensor(0.5), False, retain_graph=True)
    return engine.calls


def scenario_backward_engine_backward_raises():
    wrapper = DeepSpeedEngineWrapper(RecordingEngine(fail_in="backward"))
    wrapper.backward(torch.tensor(1.0))


def scenario_backward_engine_step_raises():
    wrapper = DeepSpeedEngineWrapper(RecordingEngine(fail_in="step"))
    wrapper.backward(torch.tensor(1.0))


def scenario_backward_after_engine_step_failure_calls_seen():
    engine = RecordingEngine(fail_in="step")
    wrapper = DeepSpeedEngineWrapper(engine)
    try:
        wrapper.backward(torch.tensor(1.0))
    except RuntimeError:
        pass
    wrapper.backward(torch.tensor(2.0), sync_gradients=False)
    return engine.calls


def scenario_grad_norm_integer_tensor():
    wrapper = DeepSpeedEngineWrapper(RecordingEngine(grad_norm=torch.tensor(3)))
    return wrapper.get_global_grad_norm()


def scenario_grad_norm_double_tensor():
    wrapper = DeepSpeedEngineWrapper(RecordingEngine(grad_norm=torch.tensor(0.75, dtype=torch.float64)))
    return wrapper.get_global_grad_norm()


def scenario_grad_norm_python_integer():
    wrapper = DeepSpeedEngineWrapper(RecordingEngine(grad_norm=7))
    return wrapper.get_global_grad_norm()


def scenario_grad_norm_none_then_backward_then_none():
    engine = RecordingEngine(grad_norm=None)
    wrapper = DeepSpeedEngineWrapper(engine)
    first = wrapper.get_global_grad_norm()
    wrapper.backward(torch.tensor(1.0))
    second = wrapper.get_global_grad_norm()
    return [first, second, engine.calls]


def scenario_dummy_optim_only_params():
    optimizer = DummyOptim(["weight", "bias"])
    return [optimizer.params, optimizer.lr, optimizer.weight_decay, optimizer.kwargs]


def scenario_dummy_optim_none_params_and_none_lr():
    optimizer = DummyOptim(None, lr=None, weight_decay=None)
    return [optimizer.params, optimizer.lr, optimizer.weight_decay, optimizer.kwargs]


def scenario_dummy_optim_negative_lr_and_extra_keywords():
    optimizer = DummyOptim([], -1.0, 0.5, betas=(0.9, 0.99), amsgrad=True)
    return [optimizer.params, optimizer.lr, optimizer.weight_decay, sorted(optimizer.kwargs.items())]


def scenario_dummy_optim_keyword_named_kwargs():
    optimizer = DummyOptim([1], kwargs={"eps": 1e-6})
    return [optimizer.params, optimizer.lr, optimizer.weight_decay, optimizer.kwargs]


def scenario_dummy_scheduler_only_optimizer():
    scheduler = DummyScheduler("optimizer")
    return [
        scheduler.optimizer,
        scheduler.total_num_steps,
        scheduler.warmup_num_steps,
        scheduler.lr_scheduler_callable,
        scheduler.kwargs,
    ]


def scenario_dummy_scheduler_zero_steps_and_extra_keywords():
    scheduler = DummyScheduler(None, 0, 0, None, warmup_type="linear", last_batch_iteration=-1)
    return [
        scheduler.optimizer,
        scheduler.total_num_steps,
        scheduler.warmup_num_steps,
        scheduler.lr_scheduler_callable,
        sorted(scheduler.kwargs.items()),
    ]


def scenario_dummy_scheduler_warmup_larger_than_total():
    scheduler = DummyScheduler("optimizer", total_num_steps=5, warmup_num_steps=50)
    return [scheduler.total_num_steps, scheduler.warmup_num_steps, scheduler.kwargs]


def scenario_dummy_scheduler_over_dummy_optim():
    scheduler = DummyScheduler(DummyOptim([1, 2], lr=0.01), total_num_steps=10, warmup_num_steps=2)
    return [
        scheduler.optimizer.params,
        scheduler.optimizer.lr,
        scheduler.optimizer.weight_decay,
        scheduler.total_num_steps,
        scheduler.warmup_num_steps,
    ]


def scenario_optimizer_wrapper_step_and_zero_grad_three_rounds():
    Accelerator(cpu=True)
    parameter = make_parameter()
    wrapper = DeepSpeedOptimizerWrapper(torch.optim.SGD([parameter], lr=0.1, momentum=0.9))
    results = []
    for _ in range(3):
        results.append([wrapper.step(), wrapper.zero_grad(), wrapper.step_was_skipped])
    return [results, parameter.detach().tolist(), parameter.grad.tolist(), wrapper.state_dict()["state"]]


def scenario_optimizer_wrapper_zero_grad_set_to_none_true():
    Accelerator(cpu=True)
    parameter = make_parameter()
    wrapper = DeepSpeedOptimizerWrapper(torch.optim.SGD([parameter], lr=0.1))
    result = wrapper.zero_grad(set_to_none=True)
    return [result, parameter.grad.tolist()]


def scenario_optimizer_wrapper_overflow_toggled():
    Accelerator(cpu=True)
    flags = [False]
    wrapper = DeepSpeedOptimizerWrapper(OverflowSGD([make_parameter()], flags))
    seen = [wrapper.step_was_skipped]
    flags[0] = True
    seen.append(wrapper.step_was_skipped)
    wrapper.step()
    seen.append(wrapper.step_was_skipped)
    flags[0] = False
    seen.append(wrapper.step_was_skipped)
    return seen


def scenario_optimizer_wrapper_param_groups_of_two_groups():
    Accelerator(cpu=True)
    optimizer = torch.optim.SGD(
        [{"params": [make_parameter()], "lr": 0.5}, {"params": [make_parameter()]}], lr=0.1, weight_decay=0.01
    )
    wrapper = DeepSpeedOptimizerWrapper(optimizer)
    wrapper.step()
    return [[group["lr"], group["weight_decay"], len(group["params"])] for group in wrapper.param_groups]


def scenario_scheduler_wrapper_five_steps():
    Accelerator(cpu=True)
    optimizer = torch.optim.SGD([make_parameter()], lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    wrapper = DeepSpeedSchedulerWrapper(scheduler, DeepSpeedOptimizerWrapper(optimizer))
    results = [wrapper.step() for _ in range(5)]
    return [results, wrapper.get_last_lr(), wrapper.state_dict()["last_epoch"]]


def scenario_scheduler_wrapper_list_of_two_optimizers():
    Accelerator(cpu=True)
    optimizer = torch.optim.SGD([make_parameter()], lr=0.2)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.1)
    wrapped = DeepSpeedOptimizerWrapper(optimizer)
    wrapper = DeepSpeedSchedulerWrapper(scheduler, [wrapped, wrapped])
    wrapper.step()
    return [wrapper.get_last_lr(), wrapper.state_dict()["last_epoch"]]


def scenario_active_plugin_of_cpu_accelerator_state():
    accelerator = Accelerator(cpu=True)
    return get_active_deepspeed_plugin(accelerator.state)


def scenario_active_plugin_of_cpu_partial_state():
    return get_active_deepspeed_plugin(PartialState(cpu=True))
