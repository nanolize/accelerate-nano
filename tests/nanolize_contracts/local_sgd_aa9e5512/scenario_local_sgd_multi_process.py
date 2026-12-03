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
Scenarios of LocalSGD on several CPU processes, launched with `accelerate.debug_launcher`.

Each process sets the parameters of its copy of a one-weight model to a value of its own, adds an amount of its own
before each `step()`, and writes down what the parameters hold. A scenario returns what all processes wrote, in the
order of their ranks. No scenario creates an `Accelerator` in the calling process: the launched ones are forks of it.
"""

import json

import torch

from accelerate import Accelerator, debug_launcher
from accelerate.local_sgd import LocalSGD


def worker(out_dir, starts, increments, local_sgd_steps, steps_per_block, blocks, steps_after, enabled):
    accelerator = Accelerator(cpu=True)
    rank = accelerator.process_index
    model = accelerator.prepare(torch.nn.Linear(1, 1, bias=False))
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(starts[rank])

    def advance():
        with torch.no_grad():
            for param in model.parameters():
                param.add_(increments[rank])

    def value():
        return [round(param.item(), 4) for param in model.parameters()]

    record = {"rank": rank, "grad_sync": [model.require_backward_grad_sync], "blocks": [], "after_context": []}
    local_sgd = LocalSGD(accelerator=accelerator, model=model, local_sgd_steps=local_sgd_steps, enabled=enabled)
    for _ in range(blocks):
        seen = []
        with local_sgd:
            record["grad_sync"].append(model.require_backward_grad_sync)
            for _ in range(steps_per_block):
                advance()
                local_sgd.step()
                seen.append(value())
        record["grad_sync"].append(model.require_backward_grad_sync)
        record["blocks"].append({"after_step": seen, "after_exit": value()})
    for _ in range(steps_after):
        advance()
        local_sgd.step()
        record["after_context"].append(value())
    with open(out_dir / f"rank_{rank}.json", "w", encoding="utf-8") as handle:
        json.dump(record, handle, sort_keys=True)


def launch(tmp_path, starts, increments, local_sgd_steps, steps_per_block, blocks=1, steps_after=0, enabled=True):
    args = (tmp_path, starts, increments, local_sgd_steps, steps_per_block, blocks, steps_after, enabled)
    debug_launcher(worker, args=args, num_processes=len(starts))
    records = []
    for rank in range(len(starts)):
        with open(tmp_path / f"rank_{rank}.json", encoding="utf-8") as handle:
            records.append(json.load(handle))
    return records


def scenario_two_processes_seven_steps_sync_every_three(tmp_path):
    return launch(tmp_path, [1.0, 9.0], [2.0, -4.0], local_sgd_steps=3, steps_per_block=7)


def scenario_two_processes_not_enabled_sync_every_step(tmp_path):
    return launch(tmp_path, [1.0, 9.0], [2.0, -4.0], local_sgd_steps=1, steps_per_block=3, enabled=False)


def scenario_four_processes_sync_every_second_step(tmp_path):
    return launch(tmp_path, [0.0, 8.0, 16.0, 40.0], [1.0, 2.0, 4.0, 9.0], local_sgd_steps=2, steps_per_block=4)


def scenario_two_processes_no_step_inside_context(tmp_path):
    return launch(tmp_path, [1.0, 9.0], [2.0, -4.0], local_sgd_steps=2, steps_per_block=0)


def scenario_two_processes_same_object_entered_twice_three_steps_each(tmp_path):
    return launch(tmp_path, [1.0, 9.0], [2.0, -4.0], local_sgd_steps=2, steps_per_block=3, blocks=2)


def scenario_two_processes_steps_after_context_left(tmp_path):
    return launch(tmp_path, [1.0, 9.0], [2.0, -4.0], local_sgd_steps=2, steps_per_block=1, steps_after=4)
