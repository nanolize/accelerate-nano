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

# ModelHook, SequentialHook, add_hook_to_module, remove_hook_from_module and remove_hook_from_submodules.
import inspect

import pytest
import torch
import torch.nn as nn

from accelerate.hooks import (
    ModelHook,
    SequentialHook,
    add_hook_to_module,
    remove_hook_from_module,
    remove_hook_from_submodules,
)


class Doubler(nn.Module):
    def forward(self, x, offset=0):
        return x * 2 + offset


class Nested(nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = Doubler()

    def forward(self, x):
        return self.inner(x) + 100


class AddToInput(ModelHook):
    def __init__(self, amount):
        self.amount = amount

    def pre_forward(self, module, *args, **kwargs):
        return (args[0] + self.amount,) + args[1:], kwargs


class TimesInput(ModelHook):
    def __init__(self, factor):
        self.factor = factor

    def pre_forward(self, module, *args, **kwargs):
        return (args[0] * self.factor,) + args[1:], kwargs


class AddToOutput(ModelHook):
    def __init__(self, amount):
        self.amount = amount

    def post_forward(self, module, output):
        return output + self.amount


class TimesOutput(ModelHook):
    def __init__(self, factor):
        self.factor = factor

    def post_forward(self, module, output):
        return output * self.factor


class Recorder(ModelHook):
    def __init__(self, name, events):
        self.name = name
        self.events = events

    def init_hook(self, module):
        self.events.append((self.name, "init"))
        return module

    def pre_forward(self, module, *args, **kwargs):
        self.events.append((self.name, "pre", len(args), sorted(kwargs)))
        return args, kwargs

    def post_forward(self, module, output):
        self.events.append((self.name, "post"))
        return output

    def detach_hook(self, module):
        self.events.append((self.name, "detach"))
        return module


def test_model_hook_callbacks_pass_their_arguments_through():
    hook = ModelHook()
    module = Doubler()
    assert hook.no_grad is False
    assert hook.init_hook(module) == module
    assert hook.detach_hook(module) == module
    assert hook.pre_forward(module, 1, "two", key=3) == ((1, "two"), {"key": 3})
    assert hook.pre_forward(module) == ((), {})
    assert hook.post_forward(module, {"out": 5}) == {"out": 5}
    assert hook.post_forward(module, None) is None


def test_sequential_hook_keeps_its_hooks_in_order():
    first, second = ModelHook(), ModelHook()
    hook = SequentialHook(first, second)
    assert isinstance(hook, ModelHook)
    assert list(hook.hooks) == [first, second]
    assert list(SequentialHook().hooks) == []


def test_sequential_hook_pre_forward_feeds_each_hook_the_previous_result():
    module = Doubler()
    args, kwargs = SequentialHook(AddToInput(1), TimesInput(10)).pre_forward(module, 2, offset=7)
    assert args == (30,)
    assert kwargs == {"offset": 7}
    args, kwargs = SequentialHook(TimesInput(10), AddToInput(1)).pre_forward(module, 2, offset=7)
    assert args == (21,)
    assert kwargs == {"offset": 7}


def test_sequential_hook_post_forward_feeds_each_hook_the_previous_result():
    module = Doubler()
    assert SequentialHook(AddToOutput(1), TimesOutput(10)).post_forward(module, 2) == 30
    assert SequentialHook(TimesOutput(10), AddToOutput(1)).post_forward(module, 2) == 21


def test_sequential_hook_without_hooks_changes_nothing():
    module = Doubler()
    hook = SequentialHook()
    assert hook.init_hook(module) == module
    assert hook.pre_forward(module, 4, offset=1) == ((4,), {"offset": 1})
    assert hook.post_forward(module, 9) == 9
    assert hook.detach_hook(module) == module


def test_sequential_hook_runs_init_and_detach_of_every_hook_in_order():
    events = []
    module = Doubler()
    hook = SequentialHook(Recorder("a", events), Recorder("b", events), Recorder("c", events))
    assert hook.init_hook(module) == module
    assert events == [("a", "init"), ("b", "init"), ("c", "init")]
    del events[:]
    assert hook.detach_hook(module) == module
    assert events == [("a", "detach"), ("b", "detach"), ("c", "detach")]


def test_sequential_hook_init_passes_on_the_module_each_hook_returns():
    replacement = Nested()
    seen = []

    class Replace(ModelHook):
        def init_hook(self, module):
            return replacement

        def detach_hook(self, module):
            return replacement

    class See(ModelHook):
        def init_hook(self, module):
            seen.append(module)
            return module

        def detach_hook(self, module):
            seen.append(module)
            return module

    hook = SequentialHook(Replace(), See())
    assert hook.init_hook(Doubler()) == replacement
    assert hook.detach_hook(Doubler()) == replacement
    assert seen == [replacement, replacement]


def test_add_hook_runs_pre_and_post_forward_around_forward():
    module = Doubler()
    x = torch.tensor([1.0, 2.0])
    assert module(x).tolist() == [2.0, 4.0]

    returned = add_hook_to_module(module, SequentialHook(AddToInput(1), AddToOutput(0.5)))
    assert returned == module
    assert module(x).tolist() == [4.5, 6.5]
    # Keyword arguments reach forward as well.
    assert module(x, offset=10).tolist() == [14.5, 16.5]


def test_add_hook_keeps_name_and_signature_of_forward():
    module = Doubler()
    add_hook_to_module(module, ModelHook())
    assert module.forward.__name__ == "forward"
    assert list(inspect.signature(module.forward).parameters) == ["x", "offset"]
    add_hook_to_module(module, ModelHook(), append=True)
    assert module.forward.__name__ == "forward"
    assert list(inspect.signature(module.forward).parameters) == ["x", "offset"]


def test_add_hook_calls_init_hook_once_and_passes_call_arguments_to_pre_forward():
    events = []
    module = Doubler()
    add_hook_to_module(module, Recorder("a", events))
    assert events == [("a", "init")]
    module(torch.ones(1), offset=3)
    assert events == [("a", "init"), ("a", "pre", 1, ["offset"]), ("a", "post")]
    module(torch.ones(1), 3)
    assert events[3:] == [("a", "pre", 2, []), ("a", "post")]


def test_add_hook_replaces_an_existing_hook_by_default():
    module = Doubler()
    x = torch.tensor([1.0])
    add_hook_to_module(module, AddToOutput(1))
    assert module(x).tolist() == [3.0]
    add_hook_to_module(module, AddToOutput(5))
    assert module(x).tolist() == [7.0]
    # One removal restores the original forward: the hooks were not stacked.
    remove_hook_from_module(module)
    assert module(x).tolist() == [2.0]


def test_add_hook_with_append_chains_old_hook_before_new_hook():
    module = Doubler()
    x = torch.tensor([1.0])
    add_hook_to_module(module, AddToOutput(1))
    add_hook_to_module(module, TimesOutput(10), append=True)
    # (1 * 2 + 1) * 10: the hook that was there first is applied first.
    assert module(x).tolist() == [30.0]
    add_hook_to_module(module, AddToOutput(4), append=True)
    assert module(x).tolist() == [34.0]
    remove_hook_from_module(module)
    assert module(x).tolist() == [2.0]


def test_add_hook_with_append_on_a_module_without_hook_attaches_the_hook_alone():
    module = Doubler()
    x = torch.tensor([1.0])
    add_hook_to_module(module, AddToOutput(1), append=True)
    assert module(x).tolist() == [3.0]
    remove_hook_from_module(module)
    assert module(x).tolist() == [2.0]


def test_no_grad_of_the_hook_decides_whether_forward_tracks_gradients():
    module = nn.Linear(2, 1)
    x = torch.ones(1, 2)
    hook = ModelHook()
    add_hook_to_module(module, hook)
    assert module(x).requires_grad is True

    class NoGradHook(ModelHook):
        no_grad = True

    add_hook_to_module(module, NoGradHook())
    assert module(x).requires_grad is False
    remove_hook_from_module(module)
    assert module(x).requires_grad is True


def test_no_grad_hook_gives_the_same_values_as_the_plain_forward():
    module = nn.Linear(2, 1)
    with torch.no_grad():
        module.weight.copy_(torch.tensor([[0.5, -1.0]]))
        module.bias.copy_(torch.tensor([0.25]))

    class NoGradHook(ModelHook):
        no_grad = True

    add_hook_to_module(module, NoGradHook())
    output = module(torch.tensor([[2.0, 1.0]]))
    assert output.shape == (1, 1)
    assert output.flatten().tolist() == pytest.approx([0.25])


def test_remove_hook_restores_forward_and_calls_detach_hook_once():
    events = []
    module = Doubler()
    x = torch.tensor([3.0])
    add_hook_to_module(module, SequentialHook(Recorder("a", events), AddToOutput(1)))
    assert module(x).tolist() == [7.0]
    del events[:]

    returned = remove_hook_from_module(module)
    assert returned == module
    assert events == [("a", "detach")]
    assert module(x).tolist() == [6.0]
    assert events == [("a", "detach")]

    # A second removal finds no hook: nothing is detached again and forward still works.
    assert remove_hook_from_module(module) == module
    assert events == [("a", "detach")]
    assert module(x).tolist() == [6.0]


def test_remove_hook_from_a_module_that_never_had_one_returns_it_unchanged():
    module = Doubler()
    assert remove_hook_from_module(module) == module
    assert remove_hook_from_module(module, recurse=True) == module
    assert module(torch.tensor([1.0])).tolist() == [2.0]


def test_hook_can_be_attached_again_after_removal():
    module = Doubler()
    x = torch.tensor([1.0])
    add_hook_to_module(module, AddToOutput(1))
    remove_hook_from_module(module)
    add_hook_to_module(module, AddToOutput(2))
    assert module(x).tolist() == [4.0]
    remove_hook_from_module(module)
    assert module(x).tolist() == [2.0]


def test_remove_hook_without_recurse_leaves_hooks_of_children():
    model = Nested()
    x = torch.tensor([1.0])
    add_hook_to_module(model, AddToOutput(1000))
    add_hook_to_module(model.inner, AddToOutput(10))
    assert model(x).tolist() == [1112.0]

    remove_hook_from_module(model)
    assert model(x).tolist() == [112.0]


def test_remove_hook_with_recurse_removes_hooks_of_children():
    model = Nested()
    x = torch.tensor([1.0])
    add_hook_to_module(model, AddToOutput(1000))
    add_hook_to_module(model.inner, AddToOutput(10))

    assert remove_hook_from_module(model, recurse=True) == model
    assert model(x).tolist() == [102.0]


def test_remove_hook_from_submodules_removes_every_hook_and_detaches_each():
    events = []
    model = Nested()
    x = torch.tensor([1.0])
    add_hook_to_module(model, SequentialHook(Recorder("outer", events), AddToOutput(1000)))
    add_hook_to_module(model.inner, SequentialHook(Recorder("inner", events), AddToOutput(10)))
    assert model(x).tolist() == [1112.0]
    del events[:]

    assert remove_hook_from_submodules(model) is None
    assert events == [("outer", "detach"), ("inner", "detach")]
    assert model(x).tolist() == [102.0]

    # Nothing is left to remove.
    remove_hook_from_submodules(model)
    assert events == [("outer", "detach"), ("inner", "detach")]
    assert model(x).tolist() == [102.0]
