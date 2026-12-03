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

"""Sequences of `AcceleratedScheduler` calls in a single process on the CPU."""

import torch

from accelerate import Accelerator
from accelerate.optimizer import AcceleratedOptimizer
from accelerate.scheduler import AcceleratedScheduler
from accelerate.test_utils.testing import AccelerateTestCase
from accelerate.utils import GradientAccumulationPlugin


def isolated(body):
    # The accelerator and gradient states are shared by every object of a process: start and leave them empty.
    AccelerateTestCase().tearDown()
    try:
        return body()
    finally:
        AccelerateTestCase().tearDown()


def linear_decay(step):
    return 1 - step / 10


def shown(scheduler):
    return [scheduler.state_dict()["last_epoch"], [round(rate, 10) for rate in scheduler.get_last_lr()]]


def torch_setup(schedule):
    model = torch.nn.Linear(2, 4)
    torch_optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    if schedule == "lambda":
        torch_scheduler = torch.optim.lr_scheduler.LambdaLR(torch_optimizer, lr_lambda=linear_decay)
    elif schedule == "step":
        torch_scheduler = torch.optim.lr_scheduler.StepLR(torch_optimizer, step_size=2, gamma=0.1)
    elif schedule == "plateau":
        torch_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            torch_optimizer, mode="min", factor=0.5, patience=0
        )
    else:
        torch_scheduler = torch.optim.lr_scheduler.OneCycleLR(torch_optimizer, max_lr=0.01, total_steps=schedule)
    return torch_optimizer, torch_scheduler


def plain_steps(schedule, steps, **arguments):
    def body():
        Accelerator(cpu=True)
        torch_optimizer, torch_scheduler = torch_setup(schedule)
        optimizer = AcceleratedOptimizer(torch_optimizer)
        scheduler = AcceleratedScheduler(torch_scheduler, optimizer, **arguments)
        record = [shown(scheduler)]
        for _ in range(steps):
            optimizer.step()
            record.append([scheduler.step(), shown(scheduler)])
        return record

    return isolated(body)


def accumulated_steps(schedule, iterations, accelerator_arguments, **arguments):
    def body():
        accelerator = Accelerator(cpu=True, **accelerator_arguments)
        torch_optimizer, torch_scheduler = torch_setup(schedule)
        optimizer = AcceleratedOptimizer(torch_optimizer)
        scheduler = AcceleratedScheduler(torch_scheduler, optimizer, **arguments)
        optimizer.step()
        record = []
        for _ in range(iterations):
            with accelerator.accumulate():
                optimizer.step()
                scheduler.step()
            record.append([accelerator.sync_gradients, shown(scheduler)])
        return record

    return isolated(body)


def scaled_steps(inputs, optimizers=1, **arguments):
    """Mixed precision training steps; an infinite input gives infinite gradients and a skipped optimizer step."""

    def body():
        Accelerator(cpu=True)
        models = []
        scalers = []
        wrapped = []
        torch_scheduler = None
        for _ in range(optimizers):
            model = torch.nn.Linear(1, 1)
            scaler = torch.amp.GradScaler("cpu")
            torch_optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
            if torch_scheduler is None:
                torch_scheduler = torch.optim.lr_scheduler.LambdaLR(torch_optimizer, lr_lambda=linear_decay)
            models.append(model)
            scalers.append(scaler)
            wrapped.append(AcceleratedOptimizer(torch_optimizer, scaler=scaler))
        scheduler = AcceleratedScheduler(torch_scheduler, wrapped if optimizers > 1 else wrapped[0], **arguments)
        record = []
        for values in inputs:
            for model, scaler, optimizer, value in zip(models, scalers, wrapped, values):
                optimizer.zero_grad()
                scaler.scale(model(torch.tensor([[value]])).sum()).backward()
                optimizer.step()
            scheduler.step()
            record.append([[optimizer.step_was_skipped for optimizer in wrapped], shown(scheduler)])
        return record

    return isolated(body)


INFINITE = float("inf")


def scenario_lambda_schedule_three_steps():
    return plain_steps("lambda", 3)


def scenario_lambda_schedule_three_steps_split_batches():
    return plain_steps("lambda", 3, split_batches=True)


def scenario_lambda_schedule_three_steps_not_with_optimizer():
    return plain_steps("lambda", 3, step_with_optimizer=False)


def scenario_no_step_called():
    return plain_steps("lambda", 0)


def scenario_overflow_between_two_taken_steps():
    return scaled_steps([[1.0], [INFINITE], [INFINITE], [1.0]])


def scenario_overflow_on_first_step():
    return scaled_steps([[INFINITE], [1.0]])


def scenario_overflow_not_stepping_with_optimizer():
    return scaled_steps([[1.0], [INFINITE], [1.0]], step_with_optimizer=False)


def scenario_overflow_split_batches():
    return scaled_steps([[1.0], [INFINITE], [1.0]], split_batches=True)


def scenario_two_optimizers_first_then_second_overflowing():
    return scaled_steps([[1.0, 1.0], [INFINITE, 1.0], [1.0, INFINITE], [INFINITE, INFINITE], [1.0, 1.0]], optimizers=2)


def scenario_accumulation_of_three_steps_seven_iterations():
    return accumulated_steps("lambda", 7, {"gradient_accumulation_steps": 3})


def scenario_accumulation_of_two_steps_split_batches():
    return accumulated_steps("lambda", 5, {"gradient_accumulation_steps": 2}, split_batches=True)


def scenario_accumulation_of_two_steps_not_with_optimizer():
    return accumulated_steps("lambda", 5, {"gradient_accumulation_steps": 2}, step_with_optimizer=False)


def scenario_accumulation_plugin_adjust_scheduler_true():
    plugin = GradientAccumulationPlugin(num_steps=2, adjust_scheduler=True)
    return accumulated_steps("lambda", 5, {"gradient_accumulation_plugin": plugin})


def scenario_accumulation_plugin_adjust_scheduler_false():
    plugin = GradientAccumulationPlugin(num_steps=2, adjust_scheduler=False)
    return accumulated_steps("lambda", 5, {"gradient_accumulation_plugin": plugin})


def scenario_accumulation_of_two_steps_one_cycle_of_four():
    return accumulated_steps(4, 11, {"gradient_accumulation_steps": 2})


def scenario_one_cycle_of_two_stepped_five_times():
    return plain_steps(2, 5)


def scenario_one_cycle_of_one_stepped_three_times():
    return plain_steps(1, 3)


def scenario_one_cycle_of_two_split_batches_stepped_three_times():
    return plain_steps(2, 3, split_batches=True)


def scenario_one_cycle_of_two_not_with_optimizer_stepped_three_times():
    return plain_steps(2, 3, step_with_optimizer=False)


def scenario_plateau_metrics_by_position_and_keyword():
    def body():
        Accelerator(cpu=True)
        torch_optimizer, torch_scheduler = torch_setup("plateau")
        optimizer = AcceleratedOptimizer(torch_optimizer)
        scheduler = AcceleratedScheduler(torch_scheduler, optimizer)
        record = []
        for arguments, keywords in [((1.0,), {}), ((2.0,), {}), ((), {"metrics": 3.0}), ((0.5,), {})]:
            optimizer.step()
            record.append([scheduler.step(*arguments, **keywords), shown(scheduler)])
        return record

    return isolated(body)


def scenario_state_dict_of_step_schedule_after_two_steps():
    def body():
        Accelerator(cpu=True)
        torch_optimizer, torch_scheduler = torch_setup("step")
        optimizer = AcceleratedOptimizer(torch_optimizer)
        scheduler = AcceleratedScheduler(torch_scheduler, optimizer)
        for _ in range(2):
            optimizer.step()
            scheduler.step()
        state = scheduler.state_dict()
        return {key: state[key] for key in ("step_size", "gamma", "base_lrs", "last_epoch")}

    return isolated(body)


def scenario_state_saved_after_three_steps_loaded_into_new_scheduler():
    def body():
        Accelerator(cpu=True)
        torch_optimizer, torch_scheduler = torch_setup("lambda")
        optimizer = AcceleratedOptimizer(torch_optimizer)
        source = AcceleratedScheduler(torch_scheduler, optimizer)
        for _ in range(3):
            optimizer.step()
            source.step()
        saved = source.state_dict()

        torch_optimizer, torch_scheduler = torch_setup("lambda")
        optimizer = AcceleratedOptimizer(torch_optimizer)
        restored = AcceleratedScheduler(torch_scheduler, optimizer)
        record = [shown(restored), restored.load_state_dict(saved), shown(restored)]
        optimizer.step()
        restored.step()
        record.append(shown(restored))
        restored.load_state_dict(saved)
        record.append(shown(restored))
        record.append(shown(source))
        return record

    return isolated(body)


class RecordingScheduler:
    """A scheduler of the user's own, with the methods of a PyTorch scheduler, that notes how it is called."""

    def __init__(self):
        self.calls = []
        self.epoch = 0

    def step(self, *args, **kwargs):
        self.calls.append(["step", list(args), sorted(kwargs.items())])
        self.epoch += 1

    def get_last_lr(self):
        self.calls.append(["get_last_lr"])
        return [0.5**self.epoch]

    def get_lr(self):
        self.calls.append(["get_lr"])
        return [0.5 ** (self.epoch + 1)]

    def state_dict(self):
        self.calls.append(["state_dict"])
        return {"epoch": self.epoch}

    def load_state_dict(self, state_dict):
        self.calls.append(["load_state_dict", sorted(state_dict.items())])
        self.epoch = state_dict["epoch"]

    def print_lr(self, *args, **kwargs):
        self.calls.append(["print_lr", list(args), sorted(kwargs.items())])
        print("print_lr", args, sorted(kwargs.items()))
        return "printed"


def recorded_calls(**arguments):
    def body():
        Accelerator(cpu=True)
        torch_optimizer, _ = torch_setup("lambda")
        optimizer = AcceleratedOptimizer(torch_optimizer)
        recorder = RecordingScheduler()
        scheduler = AcceleratedScheduler(recorder, optimizer, **arguments)
        optimizer.step()
        returned = [
            list(recorder.calls),
            scheduler.step(),
            scheduler.step(3, metrics=0.5),
            scheduler.get_last_lr(),
            scheduler.get_lr(),
            scheduler.state_dict(),
            scheduler.load_state_dict({"epoch": 5}),
            scheduler.state_dict(),
            scheduler.print_lr(True, 0, lr=0.1),
            scheduler.print_lr(),
        ]
        return [returned, recorder.calls]

    return isolated(body)


def scenario_own_scheduler_every_method_called():
    return recorded_calls()


def scenario_own_scheduler_every_method_called_split_batches():
    return recorded_calls(split_batches=True)


def scenario_own_scheduler_every_method_called_not_with_optimizer():
    return recorded_calls(step_with_optimizer=False)


def scenario_scheduler_prepared_by_accelerator_two_steps():
    def body():
        accelerator = Accelerator(cpu=True)
        model = torch.nn.Linear(2, 4)
        torch_optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
        torch_scheduler = torch.optim.lr_scheduler.LambdaLR(torch_optimizer, lr_lambda=linear_decay)
        model, optimizer, scheduler = accelerator.prepare(model, torch_optimizer, torch_scheduler)
        record = [isinstance(scheduler, AcceleratedScheduler), shown(scheduler)]
        for _ in range(2):
            optimizer.step()
            scheduler.step()
            record.append(shown(scheduler))
        return record

    return isolated(body)
