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

"""`AcceleratedScheduler.step` in two CPU processes: one scheduler step per process for each training step."""

import json
import os
from functools import partial

import pytest
import torch

from accelerate import Accelerator, debug_launcher
from accelerate.optimizer import AcceleratedOptimizer
from accelerate.scheduler import AcceleratedScheduler
from accelerate.test_utils.testing import AccelerateTestCase


@pytest.fixture(autouse=True)
def fresh_accelerate_state():
    # The launched processes inherit the shared accelerator state: it has to be empty when they start.
    AccelerateTestCase().tearDown()
    yield
    AccelerateTestCase().tearDown()


def linear_decay(step):
    return 1 - step / 10


def training(directory, schedule="lambda", steps=1, split_batches=False, step_with_optimizer=True):
    """Runs in each launched process, and writes there what the scheduler shows after every step."""
    accelerator = Accelerator(split_batches=split_batches)
    model = torch.nn.Linear(2, 4)
    optimizer = AcceleratedOptimizer(torch.optim.SGD(model.parameters(), lr=1.0))
    if schedule == "lambda":
        torch_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer.optimizer, lr_lambda=linear_decay)
    else:
        torch_scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer.optimizer, max_lr=0.01, total_steps=3)
    scheduler = AcceleratedScheduler(
        torch_scheduler, optimizer, step_with_optimizer=step_with_optimizer, split_batches=split_batches
    )

    epochs = []
    rates = []
    for _ in range(steps):
        optimizer.step()
        scheduler.step()
        epochs.append(scheduler.state_dict()["last_epoch"])
        rates.append(scheduler.get_last_lr()[0])

    result = {"num_processes": accelerator.num_processes, "epochs": epochs, "rates": rates}
    with open(os.path.join(directory, f"process_{accelerator.process_index}.json"), "w", encoding="utf-8") as file:
        json.dump(result, file)


def launch(tmp_path, **arguments):
    debug_launcher(partial(training, str(tmp_path), **arguments), num_processes=2)
    assert sorted(os.listdir(tmp_path)) == ["process_0.json", "process_1.json"]
    results = []
    for name in sorted(os.listdir(tmp_path)):
        with open(os.path.join(tmp_path, name), encoding="utf-8") as file:
            results.append(json.load(file))
    return results


def test_each_training_step_takes_one_scheduler_step_per_process(tmp_path):
    results = launch(tmp_path, steps=3)

    assert len(results) == 2
    for result in results:
        assert result["num_processes"] == 2
        assert result["epochs"] == [2, 4, 6]
        assert result["rates"] == pytest.approx([0.8, 0.6, 0.4])


def test_split_batches_take_one_scheduler_step_whatever_the_number_of_processes(tmp_path):
    results = launch(tmp_path, steps=3, split_batches=True)

    assert len(results) == 2
    for result in results:
        assert result["num_processes"] == 2
        assert result["epochs"] == [1, 2, 3]
        assert result["rates"] == pytest.approx([0.9, 0.8, 0.7])


def test_not_stepping_with_optimizer_takes_one_scheduler_step(tmp_path):
    results = launch(tmp_path, steps=3, step_with_optimizer=False)

    assert len(results) == 2
    for result in results:
        assert result["num_processes"] == 2
        assert result["epochs"] == [1, 2, 3]
        assert result["rates"] == pytest.approx([0.9, 0.8, 0.7])


def test_one_cycle_scheduler_stops_at_its_total_steps_between_two_processes(tmp_path):
    # Three steps in the cycle and two per training step: the second training step can take only one more.
    results = launch(tmp_path, schedule="one_cycle", steps=4)

    assert len(results) == 2
    for result in results:
        assert result["num_processes"] == 2
        assert result["epochs"] == [2, 3, 3, 3]
        assert result["rates"][0] == pytest.approx(4e-08)
        assert result["rates"][1:] == pytest.approx([0.004626371026669753] * 3)
