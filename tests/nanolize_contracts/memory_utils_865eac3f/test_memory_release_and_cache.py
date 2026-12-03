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

import gc
import weakref

import pytest

from accelerate import utils
from accelerate.utils import memory
from accelerate.utils.memory import clear_device_cache


class Node:
    """An object that can sit in a reference cycle and be weakly referenced."""

    def __init__(self):
        self.partner = None


def make_unreachable_cycle():
    """Builds two objects that only reference each other and returns a weak reference to one of them."""
    first, second = Node(), Node()
    first.partner = second
    second.partner = first
    return weakref.ref(first)


@pytest.fixture
def automatic_gc_off():
    """Switches the automatic collector off, so that only an explicit collection frees a reference cycle."""
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


@pytest.fixture(params=["accelerate.utils", "accelerate.utils.memory"])
def release_memory(request):
    return {"accelerate.utils": utils, "accelerate.utils.memory": memory}[request.param].release_memory


def test_release_memory_without_objects_returns_empty_list(release_memory):
    result = release_memory()
    assert isinstance(result, list)
    assert result == []


def test_release_memory_single_object_returns_one_none(release_memory):
    result = release_memory(object())
    assert isinstance(result, list)
    assert result == [None]


def test_release_memory_returns_one_none_per_object(release_memory):
    result = release_memory("a", 2, 3.0, None, [4, 5], {"k": "v"})
    assert isinstance(result, list)
    assert result == [None, None, None, None, None, None]


def test_release_memory_result_unpacks_onto_the_same_variables(release_memory):
    a = [1.0] * 10
    b = {"weights": [2.0] * 10}
    a, b = release_memory(a, b)
    assert a is None
    assert b is None


def test_release_memory_treats_a_list_as_one_object_and_leaves_it_untouched(release_memory):
    items = [1, 2, 3]
    result = release_memory(items)
    assert result == [None]
    assert items == [1, 2, 3]

    result = release_memory(*items)
    assert result == [None, None, None]
    assert items == [1, 2, 3]


def test_release_memory_repeated_calls_return_fresh_results(release_memory):
    first = release_memory(1, 2)
    second = release_memory(*first)
    third = release_memory()
    assert first == [None, None]
    assert second == [None, None]
    assert third == []


def test_release_memory_collects_unreachable_reference_cycles(release_memory, automatic_gc_off):
    reference = make_unreachable_cycle()
    assert reference() is not None
    assert release_memory() == []
    assert reference() is None


def test_clear_device_cache_returns_none_by_default():
    assert clear_device_cache() is None
    assert clear_device_cache(False) is None
    assert clear_device_cache(garbage_collection=True) is None


def test_clear_device_cache_collects_cycles_only_when_asked(automatic_gc_off):
    reference = make_unreachable_cycle()
    assert reference() is not None

    assert clear_device_cache() is None
    assert reference() is not None
    assert clear_device_cache(garbage_collection=False) is None
    assert reference() is not None

    assert clear_device_cache(garbage_collection=True) is None
    assert reference() is None

    # A further call with nothing left to collect is harmless.
    assert clear_device_cache(garbage_collection=True) is None
    assert reference() is None
