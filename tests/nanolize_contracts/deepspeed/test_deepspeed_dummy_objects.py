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
"""`DummyOptim` and `DummyScheduler` keep what they are constructed with, for a DeepSpeed config to fill in later."""

import pytest
import torch

from accelerate.utils.deepspeed import DummyOptim, DummyScheduler


def make_parameters():
    return [torch.nn.Parameter(torch.tensor([1.0, 2.0])), torch.nn.Parameter(torch.tensor([3.0]))]


def make_scheduler(optimizer):
    return ("scheduler for", optimizer)


def test_dummy_optim_defaults():
    optimizer = DummyOptim([1, 2, 3])

    assert optimizer.params == [1, 2, 3]
    assert optimizer.lr == 0.001
    assert optimizer.weight_decay == 0
    assert optimizer.kwargs == {}


def test_dummy_optim_keeps_the_parameters_it_was_given():
    parameters = make_parameters()

    optimizer = DummyOptim(parameters)

    assert len(optimizer.params) == 2
    assert torch.equal(optimizer.params[0], torch.tensor([1.0, 2.0]))
    assert torch.equal(optimizer.params[1], torch.tensor([3.0]))


def test_dummy_optim_keeps_parameter_groups():
    groups = [{"params": [1.0], "weight_decay": 0.1}, {"params": [2.0], "weight_decay": 0.0}]

    optimizer = DummyOptim(groups, lr=5e-5)

    assert optimizer.params == [{"params": [1.0], "weight_decay": 0.1}, {"params": [2.0], "weight_decay": 0.0}]
    assert optimizer.lr == 5e-5
    assert optimizer.weight_decay == 0


def test_dummy_optim_positional_lr_and_weight_decay():
    optimizer = DummyOptim([1], 0.5, 0.01)

    assert optimizer.params == [1]
    assert optimizer.lr == 0.5
    assert optimizer.weight_decay == 0.01
    assert optimizer.kwargs == {}


def test_dummy_optim_keyword_arguments_and_params_by_name():
    optimizer = DummyOptim(params=[4], weight_decay=0.2, lr=0.3)

    assert optimizer.params == [4]
    assert optimizer.lr == 0.3
    assert optimizer.weight_decay == 0.2
    assert optimizer.kwargs == {}


def test_dummy_optim_collects_other_keyword_arguments():
    optimizer = DummyOptim([1], lr=0.1, betas=(0.9, 0.999), eps=1e-8)

    assert optimizer.lr == 0.1
    assert optimizer.weight_decay == 0
    assert optimizer.kwargs == {"betas": (0.9, 0.999), "eps": 1e-8}


def test_dummy_optim_accepts_empty_parameters_and_zero_lr():
    optimizer = DummyOptim([], lr=0, weight_decay=0)

    assert optimizer.params == []
    assert optimizer.lr == 0
    assert optimizer.weight_decay == 0
    assert optimizer.kwargs == {}


def test_dummy_optim_requires_params():
    with pytest.raises(TypeError):
        DummyOptim()


def test_dummy_optims_do_not_share_their_keyword_arguments():
    first = DummyOptim([1], momentum=0.9)
    second = DummyOptim([2])

    assert first.kwargs == {"momentum": 0.9}
    assert second.kwargs == {}
    assert first.params == [1]
    assert second.params == [2]


def test_dummy_scheduler_defaults():
    optimizer = DummyOptim([1])

    scheduler = DummyScheduler(optimizer)

    assert isinstance(scheduler.optimizer, DummyOptim)
    assert scheduler.optimizer.params == [1]
    assert scheduler.total_num_steps is None
    assert scheduler.warmup_num_steps == 0
    assert scheduler.lr_scheduler_callable is None
    assert scheduler.kwargs == {}


def test_dummy_scheduler_positional_arguments():
    scheduler = DummyScheduler("optimizer", 100, 10, make_scheduler)

    assert scheduler.optimizer == "optimizer"
    assert scheduler.total_num_steps == 100
    assert scheduler.warmup_num_steps == 10
    assert scheduler.lr_scheduler_callable == make_scheduler
    assert scheduler.lr_scheduler_callable("sgd") == ("scheduler for", "sgd")
    assert scheduler.kwargs == {}


def test_dummy_scheduler_keyword_arguments():
    scheduler = DummyScheduler(optimizer="adam", warmup_num_steps=5, total_num_steps=50)

    assert scheduler.optimizer == "adam"
    assert scheduler.total_num_steps == 50
    assert scheduler.warmup_num_steps == 5
    assert scheduler.lr_scheduler_callable is None
    assert scheduler.kwargs == {}


def test_dummy_scheduler_collects_other_keyword_arguments():
    scheduler = DummyScheduler("adam", total_num_steps=8, warmup_min_lr=0.0, warmup_max_lr=0.01)

    assert scheduler.total_num_steps == 8
    assert scheduler.warmup_num_steps == 0
    assert scheduler.kwargs == {"warmup_min_lr": 0.0, "warmup_max_lr": 0.01}


def test_dummy_scheduler_keeps_a_torch_optimizer():
    parameters = make_parameters()
    optimizer = torch.optim.SGD(parameters, lr=0.25)

    scheduler = DummyScheduler(optimizer, total_num_steps=0)

    assert isinstance(scheduler.optimizer, torch.optim.SGD)
    assert scheduler.optimizer.param_groups[0]["lr"] == 0.25
    assert scheduler.total_num_steps == 0
    assert scheduler.warmup_num_steps == 0


def test_dummy_scheduler_requires_optimizer():
    with pytest.raises(TypeError):
        DummyScheduler()
