"""fsdp2_prepare_auto_wrap_policy: the predicate it builds for each kind of plugin policy."""

import pytest
import torch
from transformers import EsmConfig, EsmModel, GPT2Config, GPT2Model

from accelerate.utils import FullyShardedDataParallelPlugin
from accelerate.utils.fsdp_utils import fsdp2_prepare_auto_wrap_policy


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(2, 2)  # 6 parameters


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = Block()
        self.b = Block()
        self.head = torch.nn.Linear(2, 1)  # 3 parameters


def matched(policy, model):
    return sorted(name for name, module in model.named_modules() if policy(module))


def tiny_gpt2():
    config = GPT2Config(
        vocab_size=10, n_positions=8, n_embd=4, n_layer=2, n_head=1, bos_token_id=1, eos_token_id=1
    )
    return GPT2Model(config)


def test_no_wrap_policy_gives_none():
    plugin = FullyShardedDataParallelPlugin(fsdp_version=2)
    assert fsdp2_prepare_auto_wrap_policy(plugin, Net()) is None

    plugin = FullyShardedDataParallelPlugin(fsdp_version=2, auto_wrap_policy="no_wrap")
    assert fsdp2_prepare_auto_wrap_policy(plugin, Net()) is None


def test_custom_callable_policy_gives_none():
    plugin = FullyShardedDataParallelPlugin(fsdp_version=2, auto_wrap_policy=lambda module: True)
    assert fsdp2_prepare_auto_wrap_policy(plugin, Net()) is None


def test_size_based_policy_is_strictly_greater_than_min_num_params():
    net = Net()
    # Block holds 6 parameters, head 3, the whole net 15
    plugin = FullyShardedDataParallelPlugin(fsdp_version=2, auto_wrap_policy="size_based_wrap", min_num_params=5)
    policy = fsdp2_prepare_auto_wrap_policy(plugin, net)
    assert callable(policy)
    assert policy(net.a) is True
    assert policy(net.a.lin) is True
    assert policy(net.head) is False
    assert policy(net) is True

    plugin = FullyShardedDataParallelPlugin(fsdp_version=2, auto_wrap_policy="size_based_wrap", min_num_params=6)
    policy = fsdp2_prepare_auto_wrap_policy(plugin, net)
    assert policy(net.a) is False  # exactly min_num_params is not enough
    assert policy(net) is True
    assert matched(policy, net) == [""]


def test_size_based_policy_default_minimum_is_zero():
    net = Net()
    plugin = FullyShardedDataParallelPlugin(fsdp_version=2, auto_wrap_policy="size_based_wrap")
    policy = fsdp2_prepare_auto_wrap_policy(plugin, net)
    assert policy(net.head) is True
    assert policy(torch.nn.ReLU()) is False  # no parameter at all: 0 > 0 is false
    assert matched(policy, net) == ["", "a", "a.lin", "b", "b.lin", "head"]


def test_transformer_policy_matches_named_classes_only():
    net = Net()
    plugin = FullyShardedDataParallelPlugin(
        fsdp_version=2, auto_wrap_policy="transformer_based_wrap", transformer_cls_names_to_wrap=["Block"]
    )
    policy = fsdp2_prepare_auto_wrap_policy(plugin, net)
    assert policy(net.a) is True
    assert policy(net.b) is True
    assert policy(net.head) is False
    assert policy(net) is False
    assert matched(policy, net) == ["a", "b"]


def test_transformer_policy_accepts_comma_separated_names():
    net = Net()
    plugin = FullyShardedDataParallelPlugin(
        fsdp_version=2, auto_wrap_policy="transformer_based_wrap", transformer_cls_names_to_wrap="Block,Linear"
    )
    policy = fsdp2_prepare_auto_wrap_policy(plugin, net)
    assert matched(policy, net) == ["a", "a.lin", "b", "b.lin", "head"]


def test_transformer_policy_without_names_matches_nothing():
    net = Net()  # a plain module names no layer class of its own
    plugin = FullyShardedDataParallelPlugin(fsdp_version=2, auto_wrap_policy="transformer_based_wrap")
    policy = fsdp2_prepare_auto_wrap_policy(plugin, net)
    assert callable(policy)
    assert policy(net.a) is False
    assert policy(net) is False
    assert matched(policy, net) == []


def test_transformer_policy_unknown_class_is_rejected():
    plugin = FullyShardedDataParallelPlugin(
        fsdp_version=2, auto_wrap_policy="transformer_based_wrap", transformer_cls_names_to_wrap=["Block", "T5Layer"]
    )
    with pytest.raises(ValueError) as excinfo:
        fsdp2_prepare_auto_wrap_policy(plugin, Net())
    assert str(excinfo.value) == "Could not find the transformer layer class T5Layer in the model."


def test_transformer_policy_defaults_to_the_models_no_split_modules():
    model = tiny_gpt2()
    plugin = FullyShardedDataParallelPlugin(fsdp_version=2, auto_wrap_policy="transformer_based_wrap")
    policy = fsdp2_prepare_auto_wrap_policy(plugin, model)
    assert matched(policy, model) == ["h.0", "h.1"]
    assert policy(model.h[0]) is True
    assert policy(model.wte) is False


def test_plugin_names_take_precedence_over_no_split_modules():
    model = tiny_gpt2()
    plugin = FullyShardedDataParallelPlugin(
        fsdp_version=2, auto_wrap_policy="transformer_based_wrap", transformer_cls_names_to_wrap=["Embedding"]
    )
    policy = fsdp2_prepare_auto_wrap_policy(plugin, model)
    assert matched(policy, model) == ["wpe", "wte"]


def test_no_split_modules_naming_absent_classes_are_skipped():
    # EsmModel names the ESMFold block among its no-split modules without holding one
    config = EsmConfig(
        vocab_size=10,
        hidden_size=4,
        num_hidden_layers=1,
        num_attention_heads=1,
        intermediate_size=4,
        max_position_embeddings=8,
        pad_token_id=0,
    )
    model = EsmModel(config)
    plugin = FullyShardedDataParallelPlugin(fsdp_version=2, auto_wrap_policy="transformer_based_wrap")
    policy = fsdp2_prepare_auto_wrap_policy(plugin, model)
    assert policy(model.encoder.layer[0]) is True
    assert policy(model.embeddings) is True
    assert matched(policy, model) == ["embeddings", "encoder.layer.0"]


def test_policy_already_resolved_to_a_partial_is_still_recognised():
    net = Net()
    plugin = FullyShardedDataParallelPlugin(
        fsdp_version=2, auto_wrap_policy="transformer_based_wrap", transformer_cls_names_to_wrap=["Block"]
    )
    plugin.set_auto_wrap_policy(net)
    policy = fsdp2_prepare_auto_wrap_policy(plugin, net)
    assert matched(policy, net) == ["a", "b"]

    # and the same call again gives an equivalent predicate
    again = fsdp2_prepare_auto_wrap_policy(plugin, net)
    assert matched(again, net) == ["a", "b"]
