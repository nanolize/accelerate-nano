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

# AlignDevicesHook and attach_align_device_hook, on the processor and the meta device only.
import pytest
import torch
import torch.nn as nn

from accelerate.hooks import (
    AlignDevicesHook,
    ModelHook,
    add_hook_to_module,
    attach_align_device_hook,
    remove_hook_from_module,
    remove_hook_from_submodules,
)


CPU = torch.device("cpu")
META = torch.device("meta")


def make_linear():
    linear = nn.Linear(2, 2)
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        linear.bias.copy_(torch.tensor([0.5, -0.5]))
    return linear


class Wrapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense = make_linear()

    def forward(self, x):
        return self.dense(x)


class DirectUse(nn.Module):
    # Uses the weights of its submodule without calling the submodule.
    def __init__(self):
        super().__init__()
        self.dense = make_linear()

    def forward(self, x):
        return x @ self.dense.weight.T + self.dense.bias


X = [[1.0, 1.0]]
EXPECTED = [3.5, 6.5]


def test_constructor_keeps_its_arguments_and_starts_without_input_device():
    weights_map = {"weight": torch.zeros(1)}
    tied = {}
    hook = AlignDevicesHook(
        execution_device="cpu",
        offload=True,
        io_same_device=True,
        weights_map=weights_map,
        offload_buffers=True,
        place_submodules=True,
        skip_keys=["a", "b"],
        tied_params_map=tied,
    )
    assert isinstance(hook, ModelHook)
    assert hook.execution_device == "cpu"
    assert hook.offload is True
    assert hook.io_same_device is True
    assert hook.weights_map == weights_map
    assert hook.offload_buffers is True
    assert hook.place_submodules is True
    assert hook.skip_keys == ["a", "b"]
    assert hook.tied_params_map == {}
    assert hook.input_device is None

    default = AlignDevicesHook()
    assert default.execution_device is None
    assert default.offload is False
    assert default.io_same_device is False
    assert default.weights_map is None
    assert default.offload_buffers is False
    assert default.place_submodules is False
    assert default.skip_keys is None
    assert default.tied_params_map is None
    assert default.input_device is None


def test_repr_of_default_hook():
    assert repr(AlignDevicesHook()) == (
        "AlignDevicesHook(execution_device=None, offload=False, io_same_device=False, "
        "offload_buffers=False, place_submodules=False, skip_keys=None)"
    )


def test_repr_shows_arguments_and_leaves_out_the_weights_map():
    hook = AlignDevicesHook(
        execution_device="cpu",
        offload=True,
        io_same_device=True,
        weights_map={"weight": torch.zeros(1)},
        offload_buffers=True,
        place_submodules=True,
        skip_keys="past_key_values",
    )
    assert repr(hook) == (
        "AlignDevicesHook(execution_device=cpu, offload=True, io_same_device=True, "
        "offload_buffers=True, place_submodules=True, skip_keys='past_key_values')"
    )
    assert repr(AlignDevicesHook(execution_device=0, skip_keys=["a", "b"])) == (
        "AlignDevicesHook(execution_device=0, offload=False, io_same_device=False, "
        "offload_buffers=False, place_submodules=False, skip_keys=['a', 'b'])"
    )


def test_init_hook_without_offload_moves_direct_tensors_to_execution_device():
    model = Wrapper()
    model.register_buffer("scale", torch.ones(1))
    hook = AlignDevicesHook(execution_device="meta")
    assert hook.init_hook(model) == model
    # The buffer is a direct tensor of the module, the weights of the submodule are not.
    assert model.scale.device == META
    assert model.dense.weight.device == CPU
    assert model.dense.bias.device == CPU


def test_init_hook_with_place_submodules_moves_tensors_of_submodules_too():
    model = Wrapper()
    hook = AlignDevicesHook(execution_device="meta", place_submodules=True)
    hook.init_hook(model)
    assert model.dense.weight.device == META
    assert model.dense.bias.device == META


def test_init_hook_without_execution_device_and_offload_leaves_the_module():
    linear = make_linear()
    hook = AlignDevicesHook()
    assert hook.init_hook(linear) == linear
    assert linear.weight.device == CPU
    assert linear.weight.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert hook.weights_map is None


def test_offload_init_hook_fills_weights_map_and_puts_parameters_on_meta():
    linear = make_linear()
    hook = AlignDevicesHook(execution_device="cpu", offload=True)
    hook.init_hook(linear)

    assert linear.weight.device == META
    assert linear.bias.device == META
    assert sorted(hook.weights_map) == ["bias", "weight"]
    assert hook.weights_map["weight"].tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert hook.weights_map["bias"].tolist() == [0.5, -0.5]
    assert hook.weights_map["weight"].device == CPU


def test_offload_init_hook_keeps_a_given_weights_map():
    linear = make_linear()
    weights_map = {"weight": torch.full((2, 2), 2.0), "bias": torch.zeros(2)}
    hook = AlignDevicesHook(execution_device="cpu", offload=True, weights_map=weights_map)
    hook.init_hook(linear)
    assert linear.weight.device == META
    assert sorted(hook.weights_map) == ["bias", "weight"]
    assert hook.weights_map["weight"].tolist() == [[2.0, 2.0], [2.0, 2.0]]
    assert hook.weights_map["bias"].tolist() == [0.0, 0.0]


def test_offload_buffers_decides_whether_buffers_are_offloaded():
    norm = nn.BatchNorm1d(2)
    hook = AlignDevicesHook(execution_device="cpu", offload=True)
    hook.init_hook(norm)
    assert norm.weight.device == META
    assert norm.running_mean.device == CPU
    assert norm.running_var.device == CPU
    assert sorted(hook.weights_map) == ["bias", "weight"]

    norm = nn.BatchNorm1d(2)
    hook = AlignDevicesHook(execution_device="cpu", offload=True, offload_buffers=True)
    hook.init_hook(norm)
    assert norm.weight.device == META
    assert norm.running_mean.device == META
    assert norm.running_var.device == META
    assert sorted(hook.weights_map) == ["bias", "num_batches_tracked", "running_mean", "running_var", "weight"]
    assert hook.weights_map["running_var"].tolist() == [1.0, 1.0]


def test_offload_pre_forward_loads_weights_and_post_forward_offloads_them_again():
    linear = make_linear()
    hook = AlignDevicesHook(execution_device="cpu", offload=True)
    hook.init_hook(linear)
    assert linear.weight.device == META

    for _ in range(2):
        args, kwargs = hook.pre_forward(linear, torch.tensor(X))
        assert kwargs == {}
        assert len(args) == 1
        assert args[0].tolist() == X
        assert linear.weight.device == CPU
        assert linear.bias.device == CPU
        assert linear.weight.tolist() == [[1.0, 2.0], [3.0, 4.0]]
        assert linear.bias.tolist() == [0.5, -0.5]

        output = torch.tensor([1.0, 2.0])
        returned = hook.post_forward(linear, output)
        assert returned.tolist() == [1.0, 2.0]
        assert linear.weight.device == META
        assert linear.bias.device == META


def test_offloaded_module_computes_with_its_weights_on_every_call():
    linear = make_linear()
    add_hook_to_module(linear, AlignDevicesHook(execution_device="cpu", offload=True))
    for _ in range(2):
        output = linear(torch.tensor(X))
        assert output.device == CPU
        assert output.flatten().tolist() == pytest.approx(EXPECTED)
        assert linear.weight.device == META


def test_offloaded_module_computes_with_the_weights_of_the_given_map():
    linear = make_linear()
    weights_map = {"weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]]), "bias": torch.tensor([10.0, 20.0])}
    add_hook_to_module(linear, AlignDevicesHook(execution_device="cpu", offload=True, weights_map=weights_map))
    output = linear(torch.tensor([[1.0, 2.0]]))
    assert output.flatten().tolist() == pytest.approx([11.0, 22.0])


def test_detach_hook_puts_offloaded_weights_back_with_their_values():
    linear = make_linear()
    hook = AlignDevicesHook(execution_device="cpu", offload=True)
    add_hook_to_module(linear, hook)
    linear(torch.tensor(X))
    assert linear.weight.device == META

    remove_hook_from_module(linear)
    assert linear.weight.device == CPU
    assert linear.bias.device == CPU
    assert linear.weight.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert linear.bias.tolist() == [0.5, -0.5]
    assert linear(torch.tensor(X)).flatten().tolist() == pytest.approx(EXPECTED)


def test_detach_hook_without_offload_returns_the_module_as_it_is():
    linear = make_linear()
    hook = AlignDevicesHook(execution_device="cpu")
    hook.init_hook(linear)
    assert hook.detach_hook(linear) == linear
    assert linear.weight.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert linear.weight.device == CPU


def test_pre_forward_sends_arguments_to_execution_device_but_not_skipped_keys():
    linear = make_linear()
    hook = AlignDevicesHook(execution_device="meta", skip_keys="keep")
    args, kwargs = hook.pre_forward(linear, torch.ones(2), [torch.ones(1)], move=torch.ones(3), keep=torch.ones(4))
    assert len(args) == 2
    assert args[0].device == META
    assert args[0].shape == (2,)
    assert args[1][0].device == META
    assert sorted(kwargs) == ["keep", "move"]
    assert kwargs["move"].device == META
    assert kwargs["keep"].device == CPU
    assert kwargs["keep"].tolist() == [1.0, 1.0, 1.0, 1.0]
    # Without io_same_device the device of the input is not recorded.
    assert hook.input_device is None

    hook = AlignDevicesHook(execution_device="meta", skip_keys=["keep", "move"])
    args, kwargs = hook.pre_forward(linear, torch.ones(2), move=torch.ones(3), keep=torch.ones(4))
    assert args[0].device == META
    assert kwargs["move"].device == CPU
    assert kwargs["keep"].device == CPU

    hook = AlignDevicesHook(execution_device="meta")
    args, kwargs = hook.pre_forward(linear, keep=torch.ones(4))
    assert args == ()
    assert kwargs["keep"].device == META


def test_pre_forward_leaves_non_tensor_arguments():
    hook = AlignDevicesHook(execution_device="meta")
    args, kwargs = hook.pre_forward(make_linear(), 3, "text", flag=True, nothing=None)
    assert args == (3, "text")
    assert kwargs == {"flag": True, "nothing": None}


def test_io_same_device_records_input_device_and_sends_output_back():
    linear = make_linear()
    hook = AlignDevicesHook(execution_device="cpu", io_same_device=True, skip_keys="x")
    assert hook.input_device is None
    # The skipped input stays where it is, on the meta device, and names the device of the input.
    args, kwargs = hook.pre_forward(linear, x=torch.ones(2, device="meta"))
    assert args == ()
    assert kwargs["x"].device == META
    assert hook.input_device == META

    output = hook.post_forward(linear, {"x": torch.ones(1), "y": torch.ones(3)})
    assert sorted(output) == ["x", "y"]
    assert output["x"].device == CPU
    assert output["y"].device == META
    assert output["y"].shape == (3,)

    # The next call records the device of its own input.
    hook.pre_forward(linear, torch.ones(2))
    assert hook.input_device == CPU
    assert hook.post_forward(linear, torch.tensor([1.0, 2.0])).tolist() == [1.0, 2.0]


def test_post_forward_without_io_same_device_leaves_the_output_where_it_is():
    linear = make_linear()
    hook = AlignDevicesHook(execution_device="cpu", skip_keys="x")
    hook.pre_forward(linear, x=torch.ones(2, device="meta"))
    assert hook.input_device is None
    output = hook.post_forward(linear, torch.tensor([1.0, 2.0]))
    assert output.device == CPU
    assert output.tolist() == [1.0, 2.0]


def test_io_same_device_without_tensor_input_leaves_the_output():
    linear = make_linear()
    hook = AlignDevicesHook(execution_device="cpu", io_same_device=True)
    hook.pre_forward(linear, 3)
    assert hook.input_device is None
    output = hook.post_forward(linear, torch.ones(2, device="meta"))
    assert output.device == META


def test_attach_align_device_hook_offloads_every_module_with_direct_tensors():
    model = Wrapper()
    assert attach_align_device_hook(model, execution_device="cpu", offload=True) is None
    assert model.dense.weight.device == META
    assert model.dense.bias.device == META
    output = model(torch.tensor(X))
    assert output.device == CPU
    assert output.flatten().tolist() == pytest.approx(EXPECTED)
    assert model.dense.weight.device == META

    remove_hook_from_submodules(model)
    assert model.dense.weight.device == CPU
    assert model.dense.weight.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert model.dense.bias.tolist() == [0.5, -0.5]


def test_attach_align_device_hook_without_offload_places_tensors_on_execution_device():
    model = Wrapper()
    attach_align_device_hook(model, execution_device="meta")
    assert model.dense.weight.device == META
    assert model.dense.bias.device == META
    output = model(torch.tensor(X))
    assert output.device == META
    assert output.shape == (1, 2)


def test_attach_align_device_hook_reads_weights_map_by_full_parameter_name():
    model = Wrapper()
    weights_map = {
        "dense.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "dense.bias": torch.tensor([10.0, 20.0]),
    }
    attach_align_device_hook(model, execution_device="cpu", offload=True, weights_map=weights_map)
    assert model.dense.weight.device == META
    output = model(torch.tensor([[1.0, 2.0]]))
    assert output.flatten().tolist() == pytest.approx([11.0, 22.0])


def test_attach_align_device_hook_prefixes_weights_map_names_with_module_name():
    linear = make_linear()
    weights_map = {
        "encoder.layer.weight": torch.tensor([[2.0, 0.0], [0.0, 2.0]]),
        "encoder.layer.bias": torch.tensor([1.0, 1.0]),
        "weight": torch.zeros(2, 2),
        "bias": torch.zeros(2),
    }
    attach_align_device_hook(
        linear, execution_device="cpu", offload=True, weights_map=weights_map, module_name="encoder.layer"
    )
    output = linear(torch.tensor([[1.0, 2.0]]))
    assert output.flatten().tolist() == pytest.approx([3.0, 5.0])


def test_attach_align_device_hook_chains_with_a_hook_that_is_already_there():
    class AddOne(ModelHook):
        def post_forward(self, module, output):
            return output + 1

    linear = make_linear()
    add_hook_to_module(linear, AddOne())
    attach_align_device_hook(linear, execution_device="cpu", offload=True)
    assert linear.weight.device == META
    output = linear(torch.tensor(X))
    assert output.flatten().tolist() == pytest.approx([4.5, 7.5])


def test_preload_module_classes_loads_weights_of_submodules_for_the_forward():
    model = DirectUse()
    attach_align_device_hook(model, execution_device="cpu", offload=True, preload_module_classes=["DirectUse"])
    assert model.dense.weight.device == META
    assert model.dense.bias.device == META
    for _ in range(2):
        output = model(torch.tensor(X))
        assert output.device == CPU
        assert output.flatten().tolist() == pytest.approx(EXPECTED)
        assert model.dense.weight.device == META

    remove_hook_from_submodules(model)
    assert model.dense.weight.device == CPU
    assert model.dense.weight.tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_preload_module_classes_is_ignored_without_offload():
    model = DirectUse()
    attach_align_device_hook(model, execution_device="cpu", preload_module_classes=["DirectUse"])
    assert model.dense.weight.device == CPU
    output = model(torch.tensor(X))
    assert output.flatten().tolist() == pytest.approx(EXPECTED)
