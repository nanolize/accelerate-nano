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

"""Sequences of `AcceleratedScheduler.step` calls in two launched CPU processes."""

import json
import os
from functools import partial

import torch

from accelerate import Accelerator, debug_launcher
from accelerate.optimizer import AcceleratedOptimizer
from accelerate.scheduler import AcceleratedScheduler
from accelerate.test_utils.testing import AccelerateTestCase


def linear_decay(step):
    return 1 - step / 10


def training(directory, schedule, steps, split_batches=False, step_with_optimizer=True):
    """Runs in each launched process, and writes there what the scheduler shows after every step."""
    accelerator = Accelerator(split_batches=split_batches)
    model = torch.nn.Linear(2, 4)
    torch_optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    if schedule == "lambda":
        torch_scheduler = torch.optim.lr_scheduler.LambdaLR(torch_optimizer, lr_lambda=linear_decay)
    else:
        torch_scheduler = torch.optim.lr_scheduler.OneCycleLR(torch_optimizer, max_lr=0.01, total_steps=schedule)
    optimizer = AcceleratedOptimizer(torch_optimizer)
    scheduler = AcceleratedScheduler(
        torch_scheduler, optimizer, step_with_optimizer=step_with_optimizer, split_batches=split_batches
    )

    record = []
    for _ in range(steps):
        optimizer.step()
        scheduler.step()
        record.append([scheduler.state_dict()["last_epoch"], [round(rate, 10) for rate in scheduler.get_last_lr()]])

    result = {"num_processes": accelerator.num_processes, "record": record}
    with open(os.path.join(directory, f"process_{accelerator.process_index}.json"), "w", encoding="utf-8") as file:
        json.dump(result, file)


def launched(directory, schedule, steps, **arguments):
    # The launched processes inherit the shared accelerator state: it has to be empty when they start.
    AccelerateTestCase().tearDown()
    try:
        debug_launcher(partial(training, str(directory), schedule, steps, **arguments), num_processes=2)
    finally:
        AccelerateTestCase().tearDown()
    results = {}
    for name in sorted(os.listdir(directory)):
        with open(os.path.join(directory, name), encoding="utf-8") as file:
            results[name] = json.load(file)
    return sorted(results.items())


def scenario_two_processes_lambda_schedule_three_steps(tmp_path):
    return launched(tmp_path, "lambda", 3)


def scenario_two_processes_split_batches_three_steps(tmp_path):
    return launched(tmp_path, "lambda", 3, split_batches=True)


def scenario_two_processes_not_with_optimizer_three_steps(tmp_path):
    return launched(tmp_path, "lambda", 3, step_with_optimizer=False)


def scenario_two_processes_one_cycle_of_three_stepped_four_times(tmp_path):
    return launched(tmp_path, 3, 4)


def scenario_two_processes_one_cycle_of_four_stepped_three_times(tmp_path):
    return launched(tmp_path, 4, 3)
