# Copyright 2025 The HuggingFace Team. All rights reserved.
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
"""
LocalSGD on several CPU processes: the model's parameters are averaged over the processes every `local_sgd_steps`
calls of `step()` and once more when the context is left.

Every test launches its processes with `accelerate.debug_launcher`. A process gives its copy of the model a value of
its own, changes it by an amount of its own before each `step()` (what an optimizer step would do), and writes what
its parameters hold after each `step()` and after the `with` block to a file of `tmp_path`. No test of this file
creates an `Accelerator` in the pytest process itself: the launched processes are forks of it.
"""

import json

import pytest
import torch

from accelerate import Accelerator, DistributedType, debug_launcher
from accelerate.local_sgd import LocalSGD


def local_sgd_worker(out_dir, starts, increments, local_sgd_steps, total_steps, enabled):
    accelerator = Accelerator(cpu=True)
    rank = accelerator.process_index
    model = accelerator.prepare(torch.nn.Linear(1, 1))
    # the values are given after `prepare`, which makes the copies of all processes equal
    weight, bias = list(model.parameters())
    with torch.no_grad():
        weight.fill_(starts[rank])
        bias.fill_(-starts[rank])

    def values():
        return [param.detach().reshape(-1).tolist() for param in model.parameters()]

    after_step = []
    step_results = []
    with LocalSGD(accelerator=accelerator, model=model, local_sgd_steps=local_sgd_steps, enabled=enabled) as local_sgd:
        yielded_local_sgd = isinstance(local_sgd, LocalSGD)
        for _ in range(total_steps):
            with torch.no_grad():
                for param in model.parameters():
                    param.add_(increments[rank])
            step_results.append(local_sgd.step())
            after_step.append(values())
    record = {
        "rank": rank,
        "num_processes": accelerator.num_processes,
        "distributed_type": str(accelerator.distributed_type),
        "yielded_local_sgd": yielded_local_sgd,
        "step_results": step_results,
        "after_step": after_step,
        "after_exit": values(),
    }
    with open(out_dir / f"rank_{rank}.json", "w", encoding="utf-8") as handle:
        json.dump(record, handle)


def launch(tmp_path, starts, increments, local_sgd_steps, total_steps, enabled=True):
    num_processes = len(starts)
    debug_launcher(
        local_sgd_worker,
        args=(tmp_path, starts, increments, local_sgd_steps, total_steps, enabled),
        num_processes=num_processes,
    )
    records = []
    for rank in range(num_processes):
        with open(tmp_path / f"rank_{rank}.json", encoding="utf-8") as handle:
            records.append(json.load(handle))
    assert [record["rank"] for record in records] == list(range(num_processes))
    assert [record["num_processes"] for record in records] == [num_processes] * num_processes
    assert [record["distributed_type"] for record in records] == [str(DistributedType.MULTI_CPU)] * num_processes
    return records


def weights(record):
    # the weight of the model after each `step()`, then after the `with` block
    return [step[0][0] for step in record["after_step"]] + [record["after_exit"][0][0]]


def biases(record):
    return [step[1][0] for step in record["after_step"]] + [record["after_exit"][1][0]]


def test_two_processes_average_every_second_step_and_on_exit(tmp_path):
    records = launch(tmp_path, starts=[0.0, 4.0], increments=[1.0, 3.0], local_sgd_steps=2, total_steps=3)

    # step 1: no synchronization, each process keeps its own value
    # step 2: 2 and 10 are averaged to 6
    # step 3: no synchronization again
    # exit:   7 and 9 are averaged to 8
    assert weights(records[0]) == pytest.approx([1.0, 6.0, 7.0, 8.0])
    assert weights(records[1]) == pytest.approx([7.0, 6.0, 9.0, 8.0])
    # every parameter of the model is averaged, not only the first one
    # the biases start at 0 and -4: 2 and 2 at step 2, 3 and 5 are averaged to 4 on exit
    assert biases(records[0]) == pytest.approx([1.0, 2.0, 3.0, 4.0])
    assert biases(records[1]) == pytest.approx([-1.0, 2.0, 5.0, 4.0])
    for record in records:
        assert record["yielded_local_sgd"] is True
        assert record["step_results"] == [None, None, None]


def test_two_processes_average_on_every_step_when_local_sgd_steps_is_one(tmp_path):
    records = launch(tmp_path, starts=[0.0, 4.0], increments=[1.0, 3.0], local_sgd_steps=1, total_steps=3)

    # each step: both processes hold the mean of what the two held before it, plus the mean increment of 2
    assert weights(records[0]) == pytest.approx([4.0, 6.0, 8.0, 8.0])
    assert weights(records[1]) == pytest.approx([4.0, 6.0, 8.0, 8.0])
    assert biases(records[0]) == pytest.approx([0.0, 2.0, 4.0, 4.0])
    assert biases(records[1]) == pytest.approx([0.0, 2.0, 4.0, 4.0])


def test_two_processes_average_only_on_exit_when_fewer_steps_than_local_sgd_steps(tmp_path):
    records = launch(tmp_path, starts=[0.0, 4.0], increments=[1.0, 3.0], local_sgd_steps=5, total_steps=4)

    # steps 1 to 4 are below local_sgd_steps=5: nothing is synchronized until the context is left
    assert weights(records[0]) == pytest.approx([1.0, 2.0, 3.0, 4.0, 10.0])
    assert weights(records[1]) == pytest.approx([7.0, 10.0, 13.0, 16.0, 10.0])
    assert biases(records[0]) == pytest.approx([1.0, 2.0, 3.0, 4.0, 6.0])
    assert biases(records[1]) == pytest.approx([-1.0, 2.0, 5.0, 8.0, 6.0])


def test_two_processes_keep_their_own_parameters_when_not_enabled(tmp_path):
    records = launch(
        tmp_path, starts=[0.0, 4.0], increments=[1.0, 3.0], local_sgd_steps=1, total_steps=3, enabled=False
    )

    # enabled=False: neither `step()` nor leaving the context averages anything
    assert weights(records[0]) == pytest.approx([1.0, 2.0, 3.0, 3.0])
    assert weights(records[1]) == pytest.approx([7.0, 10.0, 13.0, 13.0])
    assert biases(records[0]) == pytest.approx([1.0, 2.0, 3.0, 3.0])
    assert biases(records[1]) == pytest.approx([-1.0, 2.0, 5.0, 5.0])
    for record in records:
        assert record["yielded_local_sgd"] is True
        assert record["step_results"] == [None, None, None]


def test_three_processes_average_is_the_mean_over_all_processes(tmp_path):
    records = launch(tmp_path, starts=[0.0, 3.0, 12.0], increments=[0.0, 3.0, 6.0], local_sgd_steps=3, total_steps=6)

    # step 3: 0, 12 and 30 are averaged to 14; step 6: 14, 23 and 32 are averaged to 23; exit: 23 stays 23
    assert weights(records[0]) == pytest.approx([0.0, 0.0, 14.0, 14.0, 14.0, 23.0, 23.0])
    assert weights(records[1]) == pytest.approx([6.0, 9.0, 14.0, 17.0, 20.0, 23.0, 23.0])
    assert weights(records[2]) == pytest.approx([18.0, 24.0, 14.0, 20.0, 26.0, 23.0, 23.0])
    # the biases start at 0, -3 and -12: 0, 6 and 6 are averaged to 4 at step 3; 4, 13 and 22 to 13 at step 6
    assert biases(records[0]) == pytest.approx([0.0, 0.0, 4.0, 4.0, 4.0, 13.0, 13.0])
    assert biases(records[1]) == pytest.approx([0.0, 3.0, 4.0, 7.0, 10.0, 13.0, 13.0])
    assert biases(records[2]) == pytest.approx([-6.0, 0.0, 4.0, 10.0, 16.0, 13.0, 13.0])
