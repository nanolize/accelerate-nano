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
"""`DeepSpeedOptimizerWrapper` and `DeepSpeedSchedulerWrapper` leave stepping to the DeepSpeed engine.

Their `step` and `zero_grad` change nothing of what they wrap, where the wrappers they derive from do the work.
"""

import pytest
import torch

from accelerate import Accelerator
from accelerate.optimizer import AcceleratedOptimizer
from accelerate.scheduler import AcceleratedScheduler
from accelerate.utils.deepspeed import DeepSpeedOptimizerWrapper, DeepSpeedSchedulerWrapper


class OverflowSGD(torch.optim.SGD):
    """An optimizer that reports an overflow the way DeepSpeed's mixed precision optimizers do."""

    def __init__(self, params, flags):
        super().__init__(params, lr=0.1)
        self.flags = flags

    @property
    def overflow(self):
        return self.flags[0]


@pytest.fixture(autouse=True)
def accelerator():
    # The wrappers read the accelerator state, which an `Accelerator` initializes.
    return Accelerator(cpu=True)


def make_parameter():
    parameter = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    parameter.grad = torch.tensor([0.5, -1.0])
    return parameter


def test_optimizer_wrapper_is_an_accelerated_torch_optimizer():
    wrapper = DeepSpeedOptimizerWrapper(torch.optim.SGD([make_parameter()], lr=0.1))

    assert isinstance(wrapper, AcceleratedOptimizer)
    assert isinstance(wrapper, torch.optim.Optimizer)


def test_optimizer_wrapper_shows_the_wrapped_optimizer():
    parameter = make_parameter()
    wrapper = DeepSpeedOptimizerWrapper(torch.optim.SGD([parameter], lr=0.1, weight_decay=0.01))

    assert isinstance(wrapper.optimizer, torch.optim.SGD)
    assert len(wrapper.param_groups) == 1
    assert wrapper.param_groups[0]["lr"] == 0.1
    assert wrapper.param_groups[0]["weight_decay"] == 0.01
    assert len(wrapper.param_groups[0]["params"]) == 1
    assert torch.equal(wrapper.param_groups[0]["params"][0], torch.tensor([1.0, 2.0]))
    assert wrapper.defaults["lr"] == 0.1


def test_optimizer_wrapper_step_does_not_update_parameters():
    parameter = make_parameter()
    wrapper = DeepSpeedOptimizerWrapper(torch.optim.SGD([parameter], lr=0.1))

    wrapper.step()
    wrapper.step()

    assert torch.equal(parameter.detach(), torch.tensor([1.0, 2.0]))
    assert torch.equal(parameter.grad, torch.tensor([0.5, -1.0]))


def test_accelerated_optimizer_step_updates_where_the_deepspeed_wrapper_does_not():
    plain_parameter = make_parameter()
    deepspeed_parameter = make_parameter()
    plain = AcceleratedOptimizer(torch.optim.SGD([plain_parameter], lr=0.1), device_placement=False)
    wrapper = DeepSpeedOptimizerWrapper(torch.optim.SGD([deepspeed_parameter], lr=0.1))

    plain.step()
    wrapper.step()

    assert torch.allclose(plain_parameter.detach(), torch.tensor([0.95, 2.1]))
    assert torch.equal(deepspeed_parameter.detach(), torch.tensor([1.0, 2.0]))


def test_optimizer_wrapper_step_does_not_advance_optimizer_state():
    parameter = make_parameter()
    optimizer = torch.optim.Adam([parameter], lr=0.1)
    wrapper = DeepSpeedOptimizerWrapper(optimizer)

    wrapper.step()

    assert wrapper.state_dict()["state"] == {}
    assert torch.equal(parameter.detach(), torch.tensor([1.0, 2.0]))


def test_optimizer_wrapper_zero_grad_keeps_gradients():
    parameter = make_parameter()
    wrapper = DeepSpeedOptimizerWrapper(torch.optim.SGD([parameter], lr=0.1))

    wrapper.zero_grad()

    assert parameter.grad is not None
    assert torch.equal(parameter.grad, torch.tensor([0.5, -1.0]))


@pytest.mark.parametrize("set_to_none", [None, True, False])
def test_optimizer_wrapper_zero_grad_keeps_gradients_for_every_set_to_none(set_to_none):
    parameter = make_parameter()
    wrapper = DeepSpeedOptimizerWrapper(torch.optim.SGD([parameter], lr=0.1))

    wrapper.zero_grad(set_to_none=set_to_none)
    wrapper.zero_grad(set_to_none)

    assert parameter.grad is not None
    assert torch.equal(parameter.grad, torch.tensor([0.5, -1.0]))


def test_accelerated_optimizer_zero_grad_clears_where_the_deepspeed_wrapper_does_not():
    plain_parameter = make_parameter()
    deepspeed_parameter = make_parameter()
    plain = AcceleratedOptimizer(torch.optim.SGD([plain_parameter], lr=0.1), device_placement=False)
    wrapper = DeepSpeedOptimizerWrapper(torch.optim.SGD([deepspeed_parameter], lr=0.1))

    plain.zero_grad()
    wrapper.zero_grad()

    assert plain_parameter.grad is None
    assert torch.equal(deepspeed_parameter.grad, torch.tensor([0.5, -1.0]))


def test_step_then_zero_grad_sequence_leaves_everything_as_it_was():
    parameter = make_parameter()
    wrapper = DeepSpeedOptimizerWrapper(torch.optim.SGD([parameter], lr=0.1, momentum=0.9))

    for _ in range(3):
        wrapper.step()
        wrapper.zero_grad()

    assert torch.equal(parameter.detach(), torch.tensor([1.0, 2.0]))
    assert torch.equal(parameter.grad, torch.tensor([0.5, -1.0]))
    assert wrapper.state_dict()["state"] == {}
    assert wrapper.step_was_skipped is False


def test_step_was_skipped_is_false_for_optimizer_without_overflow():
    wrapper = DeepSpeedOptimizerWrapper(torch.optim.SGD([make_parameter()], lr=0.1))

    assert wrapper.step_was_skipped is False
    wrapper.step()
    assert wrapper.step_was_skipped is False


def test_step_was_skipped_reports_overflow_of_wrapped_optimizer():
    wrapper = DeepSpeedOptimizerWrapper(OverflowSGD([make_parameter()], [True]))

    assert wrapper.step_was_skipped is True


def test_step_was_skipped_reports_no_overflow_of_wrapped_optimizer():
    wrapper = DeepSpeedOptimizerWrapper(OverflowSGD([make_parameter()], [False]))

    assert wrapper.step_was_skipped is False


def test_step_was_skipped_follows_overflow_as_it_changes():
    flags = [False]
    wrapper = DeepSpeedOptimizerWrapper(OverflowSGD([make_parameter()], flags))

    assert wrapper.step_was_skipped is False
    flags[0] = True
    assert wrapper.step_was_skipped is True
    wrapper.step()
    assert wrapper.step_was_skipped is True
    flags[0] = False
    assert wrapper.step_was_skipped is False


def test_scheduler_wrapper_is_an_accelerated_scheduler():
    optimizer = torch.optim.SGD([make_parameter()], lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)

    wrapper = DeepSpeedSchedulerWrapper(scheduler, DeepSpeedOptimizerWrapper(optimizer))

    assert isinstance(wrapper, AcceleratedScheduler)
    assert isinstance(wrapper.scheduler, torch.optim.lr_scheduler.StepLR)
    assert wrapper.get_last_lr() == [0.1]


def test_scheduler_wrapper_takes_one_optimizer_or_a_list():
    optimizer = torch.optim.SGD([make_parameter()], lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    wrapped = DeepSpeedOptimizerWrapper(optimizer)

    single = DeepSpeedSchedulerWrapper(scheduler, wrapped)
    several = DeepSpeedSchedulerWrapper(scheduler, [wrapped, wrapped])
    single.step()
    several.step()

    assert isinstance(single, AcceleratedScheduler)
    assert isinstance(several, AcceleratedScheduler)
    assert single.get_last_lr() == [0.1]
    assert several.get_last_lr() == [0.1]
    assert several.state_dict()["last_epoch"] == 0


def test_scheduler_wrapper_step_does_not_change_learning_rate():
    optimizer = torch.optim.SGD([make_parameter()], lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    wrapper = DeepSpeedSchedulerWrapper(scheduler, DeepSpeedOptimizerWrapper(optimizer))

    wrapper.step()
    wrapper.step()
    wrapper.step()

    assert wrapper.get_last_lr() == [0.1]
    assert optimizer.param_groups[0]["lr"] == 0.1
    assert wrapper.state_dict()["last_epoch"] == 0


def test_accelerated_scheduler_steps_where_the_deepspeed_wrapper_does_not():
    plain_optimizer = torch.optim.SGD([make_parameter()], lr=0.1)
    plain_scheduler = torch.optim.lr_scheduler.StepLR(plain_optimizer, step_size=1, gamma=0.5)
    plain = AcceleratedScheduler(
        plain_scheduler, AcceleratedOptimizer(plain_optimizer, device_placement=False), split_batches=True
    )
    deepspeed_optimizer = torch.optim.SGD([make_parameter()], lr=0.1)
    deepspeed_scheduler = torch.optim.lr_scheduler.StepLR(deepspeed_optimizer, step_size=1, gamma=0.5)
    wrapper = DeepSpeedSchedulerWrapper(deepspeed_scheduler, DeepSpeedOptimizerWrapper(deepspeed_optimizer))

    plain_optimizer.step()
    plain.step()
    wrapper.step()

    assert plain.get_last_lr() == pytest.approx([0.05])
    assert plain.state_dict()["last_epoch"] == 1
    assert wrapper.get_last_lr() == [0.1]
    assert wrapper.state_dict()["last_epoch"] == 0


def test_scheduler_wrapper_step_is_a_no_op_also_when_optimizer_overflowed():
    flags = [True]
    optimizer = OverflowSGD([make_parameter()], flags)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    wrapper = DeepSpeedSchedulerWrapper(scheduler, DeepSpeedOptimizerWrapper(optimizer))

    wrapper.step()
    flags[0] = False
    wrapper.step()

    assert wrapper.get_last_lr() == [0.1]
    assert wrapper.state_dict()["last_epoch"] == 0
