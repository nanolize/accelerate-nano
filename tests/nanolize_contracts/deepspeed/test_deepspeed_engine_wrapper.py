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
"""`DeepSpeedEngineWrapper` drives the engine it is given: what it calls on it, in which order, and what it returns."""

import numpy as np
import pytest
import torch

from accelerate.utils.deepspeed import DeepSpeedEngineWrapper


class RecordingEngine:
    """An engine with the four methods of a DeepSpeed engine that the wrapper drives; it records every call."""

    def __init__(self, grad_norm=None, fail_backward=False):
        self.calls = []
        self.grad_norm = grad_norm
        self.fail_backward = fail_backward

    def set_gradient_accumulation_boundary(self, is_boundary):
        self.calls.append(("boundary", is_boundary))

    def backward(self, loss, **kwargs):
        if self.fail_backward:
            raise RuntimeError("backward failed in the engine")
        self.calls.append(("backward", float(loss), kwargs))

    def step(self):
        self.calls.append(("step",))

    def get_global_grad_norm(self):
        self.calls.append(("grad_norm",))
        return self.grad_norm


def test_backward_default_marks_boundary_runs_backward_then_steps():
    engine = RecordingEngine()
    wrapper = DeepSpeedEngineWrapper(engine)

    wrapper.backward(torch.tensor(3.0))

    assert engine.calls == [("boundary", True), ("backward", 3.0, {}), ("step",)]


def test_backward_with_sync_gradients_true_given_by_keyword_steps():
    engine = RecordingEngine()
    wrapper = DeepSpeedEngineWrapper(engine)

    wrapper.backward(torch.tensor(1.5), sync_gradients=True)

    assert engine.calls == [("boundary", True), ("backward", 1.5, {}), ("step",)]


def test_backward_without_sync_gradients_does_not_step():
    engine = RecordingEngine()
    wrapper = DeepSpeedEngineWrapper(engine)

    wrapper.backward(torch.tensor(0.25), sync_gradients=False)

    assert engine.calls == [("boundary", False), ("backward", 0.25, {})]


def test_backward_accepts_sync_gradients_as_second_positional_argument():
    engine = RecordingEngine()
    wrapper = DeepSpeedEngineWrapper(engine)

    wrapper.backward(torch.tensor(2.0), False)

    assert engine.calls == [("boundary", False), ("backward", 2.0, {})]


def test_backward_forwards_extra_keyword_arguments_to_engine_backward_only():
    engine = RecordingEngine()
    wrapper = DeepSpeedEngineWrapper(engine)

    wrapper.backward(torch.tensor(4.0), retain_graph=True, scale_wrt_gas=False)

    assert engine.calls == [
        ("boundary", True),
        ("backward", 4.0, {"retain_graph": True, "scale_wrt_gas": False}),
        ("step",),
    ]


def test_gradient_accumulation_sequence_steps_only_at_the_boundary():
    engine = RecordingEngine()
    wrapper = DeepSpeedEngineWrapper(engine)

    wrapper.backward(torch.tensor(1.0), sync_gradients=False)
    wrapper.backward(torch.tensor(2.0), sync_gradients=False)
    wrapper.backward(torch.tensor(3.0), sync_gradients=True)
    wrapper.backward(torch.tensor(4.0), sync_gradients=False)

    assert engine.calls == [
        ("boundary", False),
        ("backward", 1.0, {}),
        ("boundary", False),
        ("backward", 2.0, {}),
        ("boundary", True),
        ("backward", 3.0, {}),
        ("step",),
        ("boundary", False),
        ("backward", 4.0, {}),
    ]


def test_backward_error_of_the_engine_propagates_and_no_step_follows():
    engine = RecordingEngine(fail_backward=True)
    wrapper = DeepSpeedEngineWrapper(engine)

    with pytest.raises(RuntimeError, match="backward failed in the engine"):
        wrapper.backward(torch.tensor(1.0))

    assert engine.calls == [("boundary", True)]


def test_two_wrappers_drive_their_own_engines():
    first, second = RecordingEngine(), RecordingEngine()
    first_wrapper = DeepSpeedEngineWrapper(first)
    second_wrapper = DeepSpeedEngineWrapper(second)

    first_wrapper.backward(torch.tensor(1.0))
    second_wrapper.backward(torch.tensor(2.0), sync_gradients=False)

    assert first.calls == [("boundary", True), ("backward", 1.0, {}), ("step",)]
    assert second.calls == [("boundary", False), ("backward", 2.0, {})]


def test_get_global_grad_norm_converts_zero_dim_tensor_to_python_float():
    engine = RecordingEngine(grad_norm=torch.tensor(2.5))
    wrapper = DeepSpeedEngineWrapper(engine)

    norm = wrapper.get_global_grad_norm()

    assert not isinstance(norm, torch.Tensor)
    assert isinstance(norm, float)
    assert norm == 2.5
    assert engine.calls == [("grad_norm",)]


def test_get_global_grad_norm_converts_one_element_tensor_to_scalar():
    wrapper = DeepSpeedEngineWrapper(RecordingEngine(grad_norm=torch.tensor([0.5])))

    norm = wrapper.get_global_grad_norm()

    assert isinstance(norm, float)
    assert norm == 0.5


def test_get_global_grad_norm_converts_numpy_scalar_to_python_float():
    wrapper = DeepSpeedEngineWrapper(RecordingEngine(grad_norm=np.float32(1.5)))

    norm = wrapper.get_global_grad_norm()

    assert not isinstance(norm, np.generic)
    assert isinstance(norm, float)
    assert norm == 1.5


def test_get_global_grad_norm_returns_plain_float_unchanged():
    wrapper = DeepSpeedEngineWrapper(RecordingEngine(grad_norm=0.125))

    norm = wrapper.get_global_grad_norm()

    assert isinstance(norm, float)
    assert norm == 0.125


def test_get_global_grad_norm_returns_zero_as_zero():
    wrapper = DeepSpeedEngineWrapper(RecordingEngine(grad_norm=torch.tensor(0.0)))

    norm = wrapper.get_global_grad_norm()

    assert isinstance(norm, float)
    assert norm == 0.0


def test_get_global_grad_norm_returns_none_when_engine_has_no_norm_yet():
    engine = RecordingEngine(grad_norm=None)
    wrapper = DeepSpeedEngineWrapper(engine)

    assert wrapper.get_global_grad_norm() is None
    assert engine.calls == [("grad_norm",)]


def test_get_global_grad_norm_asks_the_engine_on_every_call():
    engine = RecordingEngine(grad_norm=torch.tensor(1.0))
    wrapper = DeepSpeedEngineWrapper(engine)

    assert wrapper.get_global_grad_norm() == 1.0
    wrapper.backward(torch.tensor(7.0))
    assert wrapper.get_global_grad_norm() == 1.0

    assert engine.calls == [
        ("grad_norm",),
        ("boundary", True),
        ("backward", 7.0, {}),
        ("step",),
        ("grad_norm",),
    ]
