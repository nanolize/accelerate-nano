"""Stands for tests/test_modeling_utils.py::ModelingUtilsTester::test_align_module_device_simple.

The original takes its execution device from accelerate.test_utils.torch_device, which is "cpu"
where no accelerator is visible. This file names the processor, so that it shows the same with
and without a device.
"""

import torch
import torch.nn as nn

from accelerate.utils.modeling import align_module_device


class ModelForTest(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(3, 4)
        self.batchnorm = nn.BatchNorm1d(4)
        self.linear2 = nn.Linear(4, 5)

    def forward(self, x):
        return self.linear2(self.batchnorm(self.linear1(x)))


def test_align_module_device_simple():
    model = ModelForTest()
    execution_device = torch.device("cpu")
    model_device = torch.device("cpu")

    # test default execution device
    with align_module_device(model.batchnorm):
        assert model.linear1.weight.device == model_device
        assert model.batchnorm.weight.device == model_device
        assert model.linear2.weight.device == model_device
    assert model.linear1.weight.device == model_device
    assert model.batchnorm.weight.device == model_device
    assert model.linear2.weight.device == model_device

    # test with explicit execution device
    with align_module_device(model.batchnorm, execution_device=execution_device):
        assert model.linear1.weight.device == model_device
        assert model.batchnorm.weight.device == execution_device
        assert model.linear2.weight.device == model_device
    assert model.linear1.weight.device == model_device
    assert model.batchnorm.weight.device == model_device
    assert model.linear2.weight.device == model_device
