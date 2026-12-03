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

"""What `AcceleratedScheduler` hands through to the scheduler it wraps."""

import pytest
import torch

from accelerate import Accelerator
from accelerate.optimizer import AcceleratedOptimizer
from accelerate.scheduler import AcceleratedScheduler
from accelerate.test_utils.testing import AccelerateTestCase


@pytest.fixture(autouse=True)
def fresh_accelerate_state():
    # The accelerator and gradient states are shared by every object of a process: start and leave them empty.
    AccelerateTestCase().tearDown()
    yield
    AccelerateTestCase().tearDown()


def linear_decay(step):
    return 1 - step / 10


def wrapped_optimizer(parameter_groups=None, lr=1.0):
    Accelerator(cpu=True)
    if parameter_groups is None:
        parameter_groups = torch.nn.Linear(2, 4).parameters()
    return AcceleratedOptimizer(torch.optim.SGD(parameter_groups, lr=lr))


def stepped(scheduler, optimizer, times):
    for _ in range(times):
        optimizer.step()
        scheduler.step()
    return scheduler


def test_get_last_lr_gives_one_rate_per_parameter_group():
    model = torch.nn.Linear(2, 4)
    optimizer = wrapped_optimizer([{"params": [model.weight], "lr": 1.0}, {"params": [model.bias], "lr": 0.5}])
    torch_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer.optimizer, lr_lambda=linear_decay)
    scheduler = AcceleratedScheduler(torch_scheduler, optimizer)

    assert scheduler.get_last_lr() == pytest.approx([1.0, 0.5])
    stepped(scheduler, optimizer, 1)
    assert scheduler.get_last_lr() == pytest.approx([0.9, 0.45])
    stepped(scheduler, optimizer, 9)
    assert scheduler.get_last_lr() == pytest.approx([0.0, 0.0])
    assert scheduler.get_last_lr() == torch_scheduler.get_last_lr()


def test_state_dict_is_the_wrapped_schedulers_state():
    optimizer = wrapped_optimizer()
    torch_scheduler = torch.optim.lr_scheduler.StepLR(optimizer.optimizer, step_size=2, gamma=0.1)
    scheduler = AcceleratedScheduler(torch_scheduler, optimizer)

    state = scheduler.state_dict()
    assert isinstance(state, dict)
    assert state["step_size"] == 2
    assert state["gamma"] == pytest.approx(0.1)
    assert state["base_lrs"] == pytest.approx([1.0])
    assert state["last_epoch"] == 0
    assert state == torch_scheduler.state_dict()

    stepped(scheduler, optimizer, 2)
    state = scheduler.state_dict()
    assert state["last_epoch"] == 2
    assert state["base_lrs"] == pytest.approx([1.0])
    assert scheduler.get_last_lr() == pytest.approx([0.1])
    assert state == torch_scheduler.state_dict()


def test_load_state_dict_restores_a_saved_schedule():
    optimizer = wrapped_optimizer()
    source = AcceleratedScheduler(
        torch.optim.lr_scheduler.LambdaLR(optimizer.optimizer, lr_lambda=linear_decay), optimizer
    )
    stepped(source, optimizer, 3)
    saved = source.state_dict()
    assert saved["last_epoch"] == 3

    other_optimizer = wrapped_optimizer()
    torch_scheduler = torch.optim.lr_scheduler.LambdaLR(other_optimizer.optimizer, lr_lambda=linear_decay)
    restored = AcceleratedScheduler(torch_scheduler, other_optimizer)
    assert restored.state_dict()["last_epoch"] == 0

    assert restored.load_state_dict(saved) is None
    assert restored.state_dict()["last_epoch"] == 3
    assert restored.get_last_lr() == pytest.approx([0.7])
    assert restored.state_dict() == saved
    # The wrapped scheduler is the one that was loaded, and it goes on from the saved epoch.
    assert torch_scheduler.state_dict()["last_epoch"] == 3
    stepped(restored, other_optimizer, 1)
    assert restored.state_dict()["last_epoch"] == 4
    assert restored.get_last_lr() == pytest.approx([0.6])
    # The schedule the state was saved from stays where it was.
    assert source.state_dict()["last_epoch"] == 3

    # Loading the same state again sets the schedule back.
    restored.load_state_dict(saved)
    assert restored.state_dict()["last_epoch"] == 3
    assert restored.get_last_lr() == pytest.approx([0.7])


def test_get_lr_asks_the_wrapped_scheduler_for_its_formula():
    optimizer = wrapped_optimizer()
    torch_scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer.optimizer, gamma=0.5)
    scheduler = AcceleratedScheduler(torch_scheduler, optimizer)
    stepped(scheduler, optimizer, 1)

    # The exponential formula multiplies the optimizer's present rate, so it differs from the last rate set.
    assert scheduler.get_last_lr() == pytest.approx([0.5])
    assert scheduler.get_lr() == pytest.approx([0.25])
    # Asking for it changes nothing.
    assert scheduler.get_last_lr() == pytest.approx([0.5])
    assert scheduler.state_dict()["last_epoch"] == 1


def test_get_lr_of_a_closed_form_schedule():
    optimizer = wrapped_optimizer(lr=2.0)
    torch_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer.optimizer, lr_lambda=linear_decay)
    scheduler = AcceleratedScheduler(torch_scheduler, optimizer)

    assert scheduler.get_lr() == pytest.approx([2.0])
    stepped(scheduler, optimizer, 4)
    assert scheduler.get_lr() == pytest.approx([1.2])


class AnnouncingLR(torch.optim.lr_scheduler.LambdaLR):
    """A scheduler of the user's own that announces a learning rate, as schedulers of older PyTorch did."""

    def print_lr(self, is_verbose, group, lr, epoch=None):
        if is_verbose:
            print(f"group {group}: lr {lr:.4e} at epoch {epoch}")
        return (group, lr, epoch)


def test_print_lr_hands_arguments_and_result_through(capsys):
    optimizer = wrapped_optimizer()
    scheduler = AcceleratedScheduler(AnnouncingLR(optimizer.optimizer, lr_lambda=linear_decay), optimizer)

    assert scheduler.print_lr(True, 0, 0.5) == (0, 0.5, None)
    assert capsys.readouterr().out == "group 0: lr 5.0000e-01 at epoch None\n"

    assert scheduler.print_lr(True, group=1, lr=0.25, epoch=3) == (1, 0.25, 3)
    assert capsys.readouterr().out == "group 1: lr 2.5000e-01 at epoch 3\n"

    assert scheduler.print_lr(False, 2, 0.125, 7) == (2, 0.125, 7)
    assert capsys.readouterr().out == ""

    with pytest.raises(TypeError):
        scheduler.print_lr()


class RecordingScheduler:
    """A scheduler of the user's own, with the methods of a PyTorch scheduler, that notes how it is called."""

    def __init__(self):
        self.calls = []
        self.epoch = 0

    def step(self, *args, **kwargs):
        self.calls.append(("step", args, kwargs))
        self.epoch += 1

    def get_last_lr(self):
        self.calls.append(("get_last_lr",))
        return [0.5**self.epoch]

    def get_lr(self):
        self.calls.append(("get_lr",))
        return [0.5 ** (self.epoch + 1)]

    def state_dict(self):
        self.calls.append(("state_dict",))
        return {"epoch": self.epoch}

    def load_state_dict(self, state_dict):
        self.calls.append(("load_state_dict", dict(state_dict)))
        self.epoch = state_dict["epoch"]

    def print_lr(self, *args, **kwargs):
        self.calls.append(("print_lr", args, kwargs))
        return "printed"


@pytest.mark.parametrize("arguments", [{}, {"split_batches": True}, {"step_with_optimizer": False}])
def test_every_method_reaches_a_scheduler_of_the_users_own(arguments):
    optimizer = wrapped_optimizer()
    recorder = RecordingScheduler()
    scheduler = AcceleratedScheduler(recorder, optimizer, **arguments)
    # Wrapping a scheduler calls none of its methods.
    assert recorder.calls == []

    optimizer.step()
    assert scheduler.step() is None
    assert scheduler.step(3, metrics=0.5) is None
    assert scheduler.get_last_lr() == [0.25]
    assert scheduler.get_lr() == [0.125]
    assert scheduler.state_dict() == {"epoch": 2}
    assert scheduler.load_state_dict({"epoch": 5}) is None
    assert scheduler.state_dict() == {"epoch": 5}
    assert scheduler.get_last_lr() == [0.03125]
    assert scheduler.print_lr(True, 0, lr=0.1) == "printed"

    assert recorder.calls == [
        ("step", (), {}),
        ("step", (3,), {"metrics": 0.5}),
        ("get_last_lr",),
        ("get_lr",),
        ("state_dict",),
        ("load_state_dict", {"epoch": 5}),
        ("state_dict",),
        ("get_last_lr",),
        ("print_lr", (True, 0), {"lr": 0.1}),
    ]
