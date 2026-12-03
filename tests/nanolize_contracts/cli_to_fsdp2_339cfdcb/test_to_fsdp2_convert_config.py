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

import pytest

from accelerate.commands.to_fsdp2 import convert_config_to_fsdp2


def messages(caplog, level):
    return [record.getMessage() for record in caplog.records if record.levelno == level]


def test_typical_fsdp1_config_is_converted():
    config = {
        "compute_environment": "LOCAL_MACHINE",
        "distributed_type": "FSDP",
        "fsdp_config": {
            "fsdp_activation_checkpointing": False,
            "fsdp_auto_wrap_policy": "TRANSFORMER_BASED_WRAP",
            "fsdp_backward_prefetch": "BACKWARD_PRE",
            "fsdp_cpu_ram_efficient_loading": True,
            "fsdp_forward_prefetch": False,
            "fsdp_ignored_modules": None,
            "fsdp_offload_params": False,
            "fsdp_sharding_strategy": "FULL_SHARD",
            "fsdp_state_dict_type": "SHARDED_STATE_DICT",
            "fsdp_sync_module_states": True,
            "fsdp_transformer_layer_cls_to_wrap": "BertLayer",
            "fsdp_use_orig_params": True,
        },
        "num_processes": 1,
    }

    result = convert_config_to_fsdp2(config)

    assert result == {
        "compute_environment": "LOCAL_MACHINE",
        "distributed_type": "FSDP",
        "fsdp_config": {
            "fsdp_activation_checkpointing": False,
            "fsdp_auto_wrap_policy": "TRANSFORMER_BASED_WRAP",
            "fsdp_cpu_ram_efficient_loading": True,
            "fsdp_ignored_modules": None,
            "fsdp_offload_params": False,
            "fsdp_reshard_after_forward": True,
            "fsdp_state_dict_type": "SHARDED_STATE_DICT",
            "fsdp_transformer_layer_cls_to_wrap": "BertLayer",
            "fsdp_version": 2,
        },
        "num_processes": 1,
    }


@pytest.mark.parametrize(
    "strategy, reshard",
    [
        ("FULL_SHARD", True),
        ("SHARD_GRAD_OP", False),
        ("HYBRID_SHARD", True),
        ("HYBRID_SHARD_ZERO2", False),
        ("NO_SHARD", False),
    ],
)
def test_sharding_strategy_becomes_reshard_after_forward(strategy, reshard):
    result = convert_config_to_fsdp2({"fsdp_config": {"fsdp_sharding_strategy": strategy}})

    assert result == {"fsdp_config": {"fsdp_reshard_after_forward": reshard, "fsdp_version": 2}}
    assert isinstance(result["fsdp_config"]["fsdp_reshard_after_forward"], bool)


@pytest.mark.parametrize(
    "strategy, reshard",
    [
        ("FULL_SHARD", True),
        ("SHARD_GRAD_OP", False),
        ("HYBRID_SHARD", True),
        ("HYBRID_SHARD_ZERO2", False),
        ("NO_SHARD", False),
    ],
)
def test_strategy_name_under_reshard_after_forward_is_mapped(strategy, reshard):
    result = convert_config_to_fsdp2({"fsdp_config": {"fsdp_version": 1, "fsdp_reshard_after_forward": strategy}})

    assert result == {"fsdp_config": {"fsdp_version": 2, "fsdp_reshard_after_forward": reshard}}
    assert isinstance(result["fsdp_config"]["fsdp_reshard_after_forward"], bool)


@pytest.mark.parametrize("value", [True, False])
def test_boolean_reshard_after_forward_is_kept(value):
    result = convert_config_to_fsdp2({"fsdp_config": {"fsdp_reshard_after_forward": value}})

    assert result == {"fsdp_config": {"fsdp_reshard_after_forward": value, "fsdp_version": 2}}
    assert isinstance(result["fsdp_config"]["fsdp_reshard_after_forward"], bool)


def test_unknown_sharding_strategy_value_is_carried_over_under_new_key():
    result = convert_config_to_fsdp2({"fsdp_config": {"fsdp_sharding_strategy": "SOMETHING_ELSE"}})

    assert result == {"fsdp_config": {"fsdp_reshard_after_forward": "SOMETHING_ELSE", "fsdp_version": 2}}


def test_removed_and_unimplemented_keys_are_dropped_with_warnings(caplog):
    config = {
        "fsdp_config": {
            "fsdp_backward_prefetch": "BACKWARD_PRE",
            "fsdp_forward_prefetch": True,
            "fsdp_sync_module_states": True,
            "fsdp_use_orig_params": True,
            "fsdp_min_num_params": 100,
        }
    }

    with caplog.at_level(logging.WARNING):
        result = convert_config_to_fsdp2(config)

    assert result == {"fsdp_config": {"fsdp_min_num_params": 100, "fsdp_version": 2}}
    assert messages(caplog, logging.WARNING) == [
        "Argument fsdp_backward_prefetch has been removed in FSDP2, skipping this key...",
        "Argument fsdp_forward_prefetch is not yet implemented in FSDP2, skipping this key...",
        "Argument fsdp_sync_module_states has been removed in FSDP2, skipping this key...",
        "Argument fsdp_use_orig_params has been removed in FSDP2, skipping this key...",
    ]


def test_only_removed_keys_leaves_just_the_version():
    result = convert_config_to_fsdp2({"fsdp_config": {"fsdp_use_orig_params": False}})

    assert result == {"fsdp_config": {"fsdp_version": 2}}


def test_keys_outside_the_mapping_are_carried_over_without_warning(caplog):
    config = {"fsdp_config": {"some_unknown_key": 5, "fsdp_ignored_modules": ["a", "b"]}}

    with caplog.at_level(logging.WARNING):
        result = convert_config_to_fsdp2(config)

    assert result == {
        "fsdp_config": {"some_unknown_key": 5, "fsdp_ignored_modules": ["a", "b"], "fsdp_version": 2},
    }
    assert messages(caplog, logging.WARNING) == []


def test_explicit_version_1_is_bumped_to_2():
    result = convert_config_to_fsdp2({"fsdp_config": {"fsdp_version": 1, "fsdp_offload_params": True}})

    assert result == {"fsdp_config": {"fsdp_version": 2, "fsdp_offload_params": True}}


def test_config_without_fsdp_section_is_returned_unchanged(caplog):
    config = {"distributed_type": "MULTI_GPU", "num_processes": 2}

    with caplog.at_level(logging.INFO):
        result = convert_config_to_fsdp2(config)

    assert result == {"distributed_type": "MULTI_GPU", "num_processes": 2}
    assert messages(caplog, logging.INFO) == ["No FSDP config found in the config file, skipping conversion..."]
    assert messages(caplog, logging.WARNING) == []


def test_empty_dict_is_returned_unchanged():
    assert convert_config_to_fsdp2({}) == {}


def test_empty_fsdp_section_is_not_given_a_version(caplog):
    with caplog.at_level(logging.INFO):
        result = convert_config_to_fsdp2({"distributed_type": "FSDP", "fsdp_config": {}})

    assert result == {"distributed_type": "FSDP", "fsdp_config": {}}
    assert messages(caplog, logging.INFO) == ["No FSDP config found in the config file, skipping conversion..."]


def test_config_already_at_version_2_is_left_alone_with_warnings(caplog):
    config = {
        "distributed_type": "FSDP",
        "fsdp_config": {
            "fsdp_version": 2,
            "fsdp_sharding_strategy": "FULL_SHARD",
            "fsdp_use_orig_params": True,
        },
    }

    with caplog.at_level(logging.WARNING):
        result = convert_config_to_fsdp2(config)

    assert result == {
        "distributed_type": "FSDP",
        "fsdp_config": {
            "fsdp_version": 2,
            "fsdp_sharding_strategy": "FULL_SHARD",
            "fsdp_use_orig_params": True,
        },
    }
    assert messages(caplog, logging.WARNING) == [
        "Config already specifies FSDP2, skipping conversion...",
        "If the config doesn't use new argument names, change `fsdp_version` to `1` and rerun the command.",
    ]


def test_converting_the_result_again_changes_nothing(caplog):
    first = convert_config_to_fsdp2(
        {"fsdp_config": {"fsdp_sharding_strategy": "SHARD_GRAD_OP", "fsdp_backward_prefetch": "NO_PREFETCH"}}
    )
    assert first == {"fsdp_config": {"fsdp_reshard_after_forward": False, "fsdp_version": 2}}
    caplog.clear()

    with caplog.at_level(logging.WARNING):
        second = convert_config_to_fsdp2(first)

    assert second == {"fsdp_config": {"fsdp_reshard_after_forward": False, "fsdp_version": 2}}
    assert messages(caplog, logging.WARNING) == [
        "Config already specifies FSDP2, skipping conversion...",
        "If the config doesn't use new argument names, change `fsdp_version` to `1` and rerun the command.",
    ]
