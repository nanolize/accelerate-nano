# Copyright 2022 The HuggingFace Team. All rights reserved.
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

"""When `AcceleratedScheduler.step` moves the wrapped scheduler, in a single process on the CPU."""

import pytest
import torch

from accelerate import Accelerator
from accelerate.optimizer import AcceleratedOptimizer
from accelerate.scheduler import AcceleratedScheduler
from accelerate.test_utils.testing import AccelerateTestCase
from accelerate.utils import GradientAccumulationPlugin


@pytest.fixture(autouse=True)
def fresh_accelerate_state():
    # The accelerator and gradient states are shared by every object of a process: start and leave them empty.
    AccelerateTestCase().tearDown()
    yield
    AccelerateTestCase().tearDown()


def linear_decay(step):
    return 1 - step / 10


def lambda_setup(lr=1.0):
    model = torch.nn.Linear(2, 4)
    optimizer = AcceleratedOptimizer(torch.optim.SGD(model.parameters(), lr=lr))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer.optimizer, lr_lambda=linear_decay)
    return optimizer, scheduler


def scaled_setup():
    """A model, the gradient scaler that decides whether its optimizer's step is skipped, the wrapped optimizer and a
    PyTorch scheduler of it."""
    model = torch.nn.Linear(1, 1)
    scaler = torch.amp.GradScaler("cpu")
    torch_optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    torch_scheduler = torch.optim.lr_scheduler.LambdaLR(torch_optimizer, lr_lambda=linear_decay)
    optimizer = AcceleratedOptimizer(torch_optimizer, scaler=scaler)
    return model, scaler, optimizer, torch_scheduler


def scaled_optimizer_step(model, scaler, optimizer, value):
    """One mixed precision training step; an infinite input gives infinite gradients, and the step is skipped."""
    optimizer.zero_grad()
    loss = model(torch.tensor([[value]])).sum()
    scaler.scale(loss).backward()
    optimizer.step()


def last_epoch(scheduler):
    return scheduler.state_dict()["last_epoch"]


@pytest.mark.parametrize("split_batches", [False, True])
@pytest.mark.parametrize("container", ["single", "list", "tuple"])
def test_single_process_moves_one_step_per_call(split_batches, container):
    Accelerator(cpu=True)
    optimizer, torch_scheduler = lambda_setup()
    optimizers = {"single": optimizer, "list": [optimizer], "tuple": (optimizer,)}[container]
    scheduler = AcceleratedScheduler(torch_scheduler, optimizers, split_batches=split_batches)

    assert scheduler.get_last_lr() == pytest.approx([1.0])
    assert last_epoch(scheduler) == 0

    optimizer.step()
    assert scheduler.step() is None
    assert scheduler.get_last_lr() == pytest.approx([0.9])
    assert last_epoch(scheduler) == 1

    optimizer.step()
    scheduler.step()
    assert scheduler.get_last_lr() == pytest.approx([0.8])
    assert last_epoch(scheduler) == 2
    # The wrapped scheduler is the one that was stepped: its optimizer has the new learning rate.
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.8)
    assert torch_scheduler.get_last_lr() == pytest.approx([0.8])


def test_default_arguments_step_with_the_optimizer():
    Accelerator(cpu=True)
    model, scaler, optimizer, torch_scheduler = scaled_setup()
    scheduler = AcceleratedScheduler(torch_scheduler, optimizer)

    scaled_optimizer_step(model, scaler, optimizer, float("inf"))
    assert optimizer.step_was_skipped is True
    assert scheduler.step() is None
    assert scheduler.get_last_lr() == pytest.approx([1.0])
    assert last_epoch(scheduler) == 0


def test_skipped_optimizer_step_holds_scheduler_until_a_step_is_taken():
    Accelerator(cpu=True)
    model, scaler, optimizer, torch_scheduler = scaled_setup()
    scheduler = AcceleratedScheduler(torch_scheduler, optimizer, step_with_optimizer=True)

    scaled_optimizer_step(model, scaler, optimizer, 1.0)
    assert optimizer.step_was_skipped is False
    scheduler.step()
    assert last_epoch(scheduler) == 1
    assert scheduler.get_last_lr() == pytest.approx([0.9])

    # Overflow: the optimizer step is skipped, and so is every scheduler step until the optimizer steps again.
    scaled_optimizer_step(model, scaler, optimizer, float("inf"))
    assert optimizer.step_was_skipped is True
    scheduler.step()
    scheduler.step()
    assert last_epoch(scheduler) == 1
    assert scheduler.get_last_lr() == pytest.approx([0.9])

    scaled_optimizer_step(model, scaler, optimizer, 1.0)
    assert optimizer.step_was_skipped is False
    scheduler.step()
    assert last_epoch(scheduler) == 2
    assert scheduler.get_last_lr() == pytest.approx([0.8])


@pytest.mark.parametrize("split_batches", [False, True])
@pytest.mark.parametrize("skipped", [0, 1])
def test_one_skipped_optimizer_among_several_holds_scheduler(skipped, split_batches):
    Accelerator(cpu=True)
    setups = [scaled_setup(), scaled_setup()]
    optimizers = [setup[2] for setup in setups]
    torch_scheduler = setups[0][3]
    scheduler = AcceleratedScheduler(torch_scheduler, optimizers, split_batches=split_batches)

    for index, (model, scaler, optimizer, _) in enumerate(setups):
        scaled_optimizer_step(model, scaler, optimizer, float("inf") if index == skipped else 1.0)
    assert [optimizer.step_was_skipped for optimizer in optimizers] == [index == skipped for index in range(2)]
    scheduler.step()
    assert last_epoch(scheduler) == 0
    assert scheduler.get_last_lr() == pytest.approx([1.0])

    for model, scaler, optimizer, _ in setups:
        scaled_optimizer_step(model, scaler, optimizer, 1.0)
    assert [optimizer.step_was_skipped for optimizer in optimizers] == [False, False]
    scheduler.step()
    assert last_epoch(scheduler) == 1
    assert scheduler.get_last_lr() == pytest.approx([0.9])


def test_not_stepping_with_optimizer_ignores_skipped_step():
    Accelerator(cpu=True)
    model, scaler, optimizer, torch_scheduler = scaled_setup()
    scheduler = AcceleratedScheduler(torch_scheduler, optimizer, step_with_optimizer=False)

    scaled_optimizer_step(model, scaler, optimizer, 1.0)
    scheduler.step()
    assert last_epoch(scheduler) == 1

    scaled_optimizer_step(model, scaler, optimizer, float("inf"))
    assert optimizer.step_was_skipped is True
    assert scheduler.step() is None
    assert last_epoch(scheduler) == 2
    assert scheduler.get_last_lr() == pytest.approx([0.8])


def accumulated_epochs(accelerator, optimizer, scheduler, iterations):
    """The wrapped scheduler's epoch after each iteration of an accumulation loop."""
    optimizer.step()
    epochs = []
    for _ in range(iterations):
        with accelerator.accumulate():
            optimizer.step()
            scheduler.step()
        epochs.append(last_epoch(scheduler))
    return epochs


@pytest.mark.parametrize("split_batches", [False, True])
def test_gradient_accumulation_steps_only_when_gradients_are_synced(split_batches):
    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=3)
    optimizer, torch_scheduler = lambda_setup()
    scheduler = AcceleratedScheduler(torch_scheduler, optimizer, split_batches=split_batches)

    assert accumulated_epochs(accelerator, optimizer, scheduler, 7) == [0, 0, 1, 1, 1, 2, 2]
    assert scheduler.get_last_lr() == pytest.approx([0.8])


def test_gradient_accumulation_plugin_without_scheduler_adjustment():
    plugin = GradientAccumulationPlugin(num_steps=2, adjust_scheduler=False)
    accelerator = Accelerator(cpu=True, gradient_accumulation_plugin=plugin)
    optimizer, torch_scheduler = lambda_setup()
    scheduler = AcceleratedScheduler(torch_scheduler, optimizer)

    assert accumulated_epochs(accelerator, optimizer, scheduler, 5) == [0, 1, 1, 2, 2]
    assert scheduler.get_last_lr() == pytest.approx([0.8])


def test_accumulation_of_one_step_steps_every_iteration():
    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=1)
    optimizer, torch_scheduler = lambda_setup()
    scheduler = AcceleratedScheduler(torch_scheduler, optimizer)

    assert accumulated_epochs(accelerator, optimizer, scheduler, 3) == [1, 2, 3]
    assert scheduler.get_last_lr() == pytest.approx([0.7])


def test_not_stepping_with_optimizer_steps_during_accumulation():
    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=2)
    optimizer, torch_scheduler = lambda_setup()
    scheduler = AcceleratedScheduler(torch_scheduler, optimizer, step_with_optimizer=False)

    assert accumulated_epochs(accelerator, optimizer, scheduler, 4) == [1, 2, 3, 4]
    assert scheduler.get_last_lr() == pytest.approx([0.6])


def test_accumulated_iterations_do_not_use_up_one_cycle_steps():
    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=2)
    model = torch.nn.Linear(2, 4)
    optimizer = AcceleratedOptimizer(torch.optim.SGD(model.parameters(), lr=1.0))
    torch_scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer.optimizer, max_lr=0.01, total_steps=4)
    scheduler = AcceleratedScheduler(torch_scheduler, optimizer)

    # Four of the first eight iterations sync the gradients and use the four steps of the cycle; nothing moves after.
    assert accumulated_epochs(accelerator, optimizer, scheduler, 11) == [0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 4]


def one_cycle_setup(total_steps):
    model = torch.nn.Linear(2, 4)
    optimizer = AcceleratedOptimizer(torch.optim.SGD(model.parameters(), lr=1.0))
    torch_scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer.optimizer, max_lr=0.01, total_steps=total_steps)
    return optimizer, torch_scheduler


def test_one_cycle_scheduler_is_not_stepped_past_its_total_steps():
    Accelerator(cpu=True)
    optimizer, torch_scheduler = one_cycle_setup(total_steps=2)
    scheduler = AcceleratedScheduler(torch_scheduler, optimizer)

    epochs = []
    rates = []
    for _ in range(5):
        optimizer.step()
        assert scheduler.step() is None
        epochs.append(last_epoch(scheduler))
        rates.append(scheduler.get_last_lr()[0])

    assert epochs == [1, 2, 2, 2, 2]
    assert rates[0] == pytest.approx(4e-08)
    assert rates[1:] == pytest.approx([0.00811745653949763] * 4)


@pytest.mark.parametrize("arguments", [{"split_batches": True}, {"step_with_optimizer": False}])
def test_one_cycle_scheduler_overrun_is_raised_without_the_per_process_loop(arguments):
    Accelerator(cpu=True)
    optimizer, torch_scheduler = one_cycle_setup(total_steps=2)
    scheduler = AcceleratedScheduler(torch_scheduler, optimizer, **arguments)

    for expected in (1, 2):
        optimizer.step()
        scheduler.step()
        assert last_epoch(scheduler) == expected

    optimizer.step()
    with pytest.raises(ValueError):
        scheduler.step()


@pytest.mark.parametrize("arguments", [{}, {"split_batches": True}, {"step_with_optimizer": False}])
def test_step_forwards_its_arguments_to_the_wrapped_scheduler(arguments):
    Accelerator(cpu=True)
    model = torch.nn.Linear(2, 4)
    optimizer = AcceleratedOptimizer(torch.optim.SGD(model.parameters(), lr=1.0))
    torch_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer.optimizer, mode="min", factor=0.5, patience=0
    )
    scheduler = AcceleratedScheduler(torch_scheduler, optimizer, **arguments)

    optimizer.step()
    scheduler.step(1.0)
    assert scheduler.get_last_lr() == pytest.approx([1.0])
    # A worse metric halves the learning rate, given by position or by keyword.
    optimizer.step()
    scheduler.step(2.0)
    assert scheduler.get_last_lr() == pytest.approx([0.5])
    optimizer.step()
    scheduler.step(metrics=3.0)
    assert scheduler.get_last_lr() == pytest.approx([0.25])
    # A better one keeps it.
    optimizer.step()
    scheduler.step(0.5)
    assert scheduler.get_last_lr() == pytest.approx([0.25])
    assert scheduler.state_dict()["best"] == pytest.approx(0.5)

    # Without the metric the wrapped scheduler's own step refuses the call.
    with pytest.raises(TypeError):
        scheduler.step()
    assert scheduler.get_last_lr() == pytest.approx([0.25])


def test_scheduler_prepared_by_accelerator_is_wrapped_and_steps():
    accelerator = Accelerator(cpu=True)
    model = torch.nn.Linear(2, 4)
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    torch_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=linear_decay)
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, torch_scheduler)

    assert isinstance(scheduler, AcceleratedScheduler)
    assert scheduler.get_last_lr() == pytest.approx([1.0])
    optimizer.step()
    scheduler.step()
    assert scheduler.get_last_lr() == pytest.approx([0.9])
    assert last_epoch(scheduler) == 1
