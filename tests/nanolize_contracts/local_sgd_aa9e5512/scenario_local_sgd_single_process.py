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
Scenarios of LocalSGD in a single process (`DistributedType.NO`), where there are no other processes to average with.
"""

import torch

from accelerate import Accelerator
from accelerate.local_sgd import LocalSGD


def make_model():
    model = torch.nn.Linear(2, 1)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.5, -2.0]]))
        model.bias.fill_(0.25)
    return model


def values(model):
    return [param.detach().reshape(-1).tolist() for param in model.parameters()]


def run(local_sgd_steps, steps, enabled=True):
    accelerator = Accelerator(cpu=True)
    model = make_model()
    results = []
    with LocalSGD(accelerator=accelerator, model=model, local_sgd_steps=local_sgd_steps, enabled=enabled) as local_sgd:
        for _ in range(steps):
            results.append(local_sgd.step())
    return {"step_results": results, "parameters": values(model)}


def scenario_single_process_local_sgd_steps_zero_three_steps():
    return run(local_sgd_steps=0, steps=3)


def scenario_single_process_local_sgd_steps_negative_three_steps():
    return run(local_sgd_steps=-2, steps=3)


def scenario_single_process_local_sgd_steps_none_not_enabled():
    return run(local_sgd_steps=None, steps=2, enabled=False)


def scenario_single_process_no_step_inside_context():
    return run(local_sgd_steps=4, steps=0)


def scenario_single_process_step_without_entering_context():
    accelerator = Accelerator(cpu=True)
    model = make_model()
    local_sgd = LocalSGD(accelerator=accelerator, model=model, local_sgd_steps=1)
    return {"step_results": [local_sgd.step(), local_sgd.step()], "parameters": values(model)}


def scenario_single_process_error_raised_inside_context():
    accelerator = Accelerator(cpu=True)
    with LocalSGD(accelerator=accelerator, model=make_model(), local_sgd_steps=1) as local_sgd:
        local_sgd.step()
        raise RuntimeError("training failed")


def scenario_single_process_model_is_not_a_module():
    accelerator = Accelerator(cpu=True)
    with LocalSGD(accelerator=accelerator, model=None, local_sgd_steps=1) as local_sgd:
        return [local_sgd.step(), local_sgd.step()]
