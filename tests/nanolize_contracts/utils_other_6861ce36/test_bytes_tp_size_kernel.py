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
import logging
import platform
import re
from types import SimpleNamespace

import pytest
from torch import nn

from accelerate import PartialState
from accelerate.utils import check_os_kernel, convert_bytes, get_model_tp_size, model_has_dtensor


@pytest.mark.parametrize(
    "size, expected",
    [
        (0, "0 bytes"),
        (1, "1 bytes"),
        (1023, "1023 bytes"),
        (1024, "1.0 KB"),
        (1536, "1.5 KB"),
        (1024**2 - 1, "1024.0 KB"),
        (1024**2, "1.0 MB"),
        (1234567, "1.18 MB"),
        (1024**3, "1.0 GB"),
        (5 * 1024**4, "5.0 TB"),
        (1024**5, "1.0 PB"),
        (1024**6, "1024.0 PB"),
    ],
)
def test_convert_bytes_picks_the_largest_unit(size, expected):
    assert convert_bytes(size) == expected


def test_convert_bytes_rounds_to_two_decimals_and_keeps_floats():
    assert convert_bytes(512.0) == "512.0 bytes"
    assert convert_bytes(0.5) == "0.5 bytes"
    assert convert_bytes(1023.999) == "1024.0 bytes"
    assert convert_bytes(1500) == "1.46 KB"
    assert convert_bytes(123456789) == "117.74 MB"


def test_convert_bytes_negative_sizes_stay_in_bytes():
    assert convert_bytes(-1) == "-1 bytes"
    assert convert_bytes(-2048) == "-2048 bytes"


def test_convert_bytes_rejects_a_size_that_is_no_number():
    with pytest.raises(TypeError):
        convert_bytes("12")
    with pytest.raises(TypeError):
        convert_bytes(None)


class PlainModel(nn.Module):
    def __init__(self, **attributes):
        super().__init__()
        for name, value in attributes.items():
            self.__dict__[name] = value


def test_get_model_tp_size_is_none_for_a_model_that_was_not_sharded():
    assert get_model_tp_size(PlainModel()) is None
    assert get_model_tp_size(nn.Linear(2, 2)) is None
    assert get_model_tp_size(PlainModel(config=SimpleNamespace())) is None
    assert get_model_tp_size(PlainModel(config=SimpleNamespace(distributed_config=None))) is None
    assert get_model_tp_size(PlainModel(tp_size=None, config=None)) is None


def test_get_model_tp_size_reads_the_model_attribute_first():
    assert get_model_tp_size(PlainModel(tp_size=2)) == 2
    config = SimpleNamespace(distributed_config=SimpleNamespace(tp_size=4))
    assert get_model_tp_size(PlainModel(tp_size=2, config=config)) == 2
    assert get_model_tp_size(PlainModel(tp_size=0, config=config)) == 0


def test_get_model_tp_size_falls_back_to_the_distributed_config():
    config = SimpleNamespace(distributed_config=SimpleNamespace(tp_size=4))
    assert get_model_tp_size(PlainModel(tp_size=None, config=config)) == 4
    assert get_model_tp_size(PlainModel(config=config)) == 4
    assert get_model_tp_size(PlainModel(config=SimpleNamespace(distributed_config={"tp_size": 8}))) == 8
    assert get_model_tp_size(PlainModel(config=SimpleNamespace(distributed_config={}))) is None
    assert get_model_tp_size(PlainModel(config=SimpleNamespace(distributed_config={"other": 3}))) is None
    assert get_model_tp_size(PlainModel(config=SimpleNamespace(distributed_config=SimpleNamespace()))) is None


def test_model_has_dtensor_is_false_for_ordinary_parameters_and_for_none():
    assert model_has_dtensor(nn.Linear(4, 4)) is False
    assert model_has_dtensor(nn.ReLU()) is False
    assert model_has_dtensor(nn.Sequential(nn.Linear(2, 2), nn.Sequential(nn.Linear(2, 1)))) is False


def test_check_os_kernel_warns_only_for_a_linux_kernel_below_5_5_0(caplog):
    PartialState()  # logging requires initialized state
    info = platform.uname()
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", info.release)
    too_old = (
        info.system == "Linux" and match is not None and tuple(int(part) for part in match.groups()) < (5, 5, 0)
    )
    with caplog.at_level(logging.WARNING):
        assert check_os_kernel() is None
    messages = [record.getMessage() for record in caplog.records if "kernel version" in record.getMessage()]
    if too_old:
        assert len(messages) == 1
        assert match.group() in messages[0]
        assert "below the recommended minimum of 5.5.0" in messages[0]
    else:
        assert messages == []
