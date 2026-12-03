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
"""add_timm_hub_prefix: the `hf-hub:` source prefix for Hub repo ids."""

import pytest

from accelerate.commands.estimate import add_timm_hub_prefix


@pytest.mark.parametrize(
    "model_name, expected",
    [
        # Hub repo ids (a namespace and a name) get the prefix.
        ("timm/resnet50.a1_in1k", "hf-hub:timm/resnet50.a1_in1k"),
        ("user/model", "hf-hub:user/model"),
        ("a/b", "hf-hub:a/b"),
        # More than one slash is still a name with a slash and without a source prefix.
        ("org/sub/model", "hf-hub:org/sub/model"),
        # The smallest name with a slash.
        ("/", "hf-hub:/"),
    ],
)
def test_repo_id_gets_hf_hub_prefix(model_name, expected):
    assert add_timm_hub_prefix(model_name) == expected


@pytest.mark.parametrize(
    "model_name",
    [
        # Bare architecture names of the timm registry.
        "resnet50",
        "resnet50.a1_in1k",
        "vit_base_patch16_224",
        # The empty name has neither a slash nor a colon.
        "",
    ],
)
def test_bare_architecture_name_is_unchanged(model_name):
    assert add_timm_hub_prefix(model_name) == model_name


@pytest.mark.parametrize(
    "model_name",
    [
        "hf-hub:timm/resnet50.a1_in1k",
        "local-dir:/path/to/model",
        "hf_hub:timm/resnet50",
        # A colon alone, with or without a slash, counts as a source prefix.
        ":",
        "a:b",
        ":/",
        "timm/resnet50:main",
    ],
)
def test_name_with_source_prefix_is_unchanged(model_name):
    assert add_timm_hub_prefix(model_name) == model_name


def test_prefix_is_added_once_only():
    once = add_timm_hub_prefix("timm/resnet50.a1_in1k")
    twice = add_timm_hub_prefix(once)
    assert once == "hf-hub:timm/resnet50.a1_in1k"
    assert twice == "hf-hub:timm/resnet50.a1_in1k"

