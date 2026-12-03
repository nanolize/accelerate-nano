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
LocalSGD refuses an accelerator whose distributed type is not one it supports.

Where these tests run no such accelerator can be had from the library alone (DeepSpeed, FSDP, MegatronLM and XLA need
their packages or a GPU), so the accelerator is a real `Accelerator`, built by its constructor, of a subclass that
reports another value from the public `distributed_type` property.
"""

import pytest
import torch

from accelerate import Accelerator, DistributedType
from accelerate.local_sgd import LocalSGD


REPORTED = []
REFUSAL = "LocalSGD is supported only for CPUs and GPUs"


class ReportingAccelerator(Accelerator):
    @property
    def distributed_type(self):
        if REPORTED:
            return REPORTED[-1]
        return super().distributed_type


@pytest.fixture(autouse=True)
def nothing_reported():
    REPORTED.clear()
    yield
    REPORTED.clear()


@pytest.mark.parametrize(
    "distributed_type",
    [DistributedType.DEEPSPEED, DistributedType.FSDP, DistributedType.XLA, DistributedType.MEGATRON_LM],
)
@pytest.mark.parametrize("enabled", [True, False])
def test_unsupported_distributed_type_is_refused(distributed_type, enabled):
    accelerator = ReportingAccelerator(cpu=True)
    model = torch.nn.Linear(1, 1)
    REPORTED.append(distributed_type)

    with pytest.raises(NotImplementedError, match=REFUSAL):
        LocalSGD(accelerator=accelerator, model=model, local_sgd_steps=2, enabled=enabled)


def test_single_process_accelerator_is_accepted_where_others_are_refused():
    accelerator = ReportingAccelerator(cpu=True)
    model = torch.nn.Linear(1, 1)
    assert accelerator.distributed_type == DistributedType.NO

    with LocalSGD(accelerator=accelerator, model=model, local_sgd_steps=2) as local_sgd:
        assert isinstance(local_sgd, LocalSGD)
        assert local_sgd.step() is None

    REPORTED.append(DistributedType.DEEPSPEED)
    with pytest.raises(NotImplementedError, match=REFUSAL):
        LocalSGD(accelerator=accelerator, model=model, local_sgd_steps=2)
