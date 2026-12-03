"""What the FSDP2 helpers show for single inputs: policy matches and checkpoint file names."""

import os

import torch

from accelerate import Accelerator
from accelerate.utils import FullyShardedDataParallelPlugin, load_fsdp_model, save_fsdp_model
from accelerate.utils.fsdp_utils import fsdp2_prepare_auto_wrap_policy, save_fsdp_optimizer


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(2, 2)


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = Block()
        self.b = Block()
        self.head = torch.nn.Linear(2, 1)


def matched(plugin):
    net = Net()
    policy = fsdp2_prepare_auto_wrap_policy(plugin, net)
    if policy is None:
        return None
    return sorted(name for name, module in net.named_modules() if policy(module))


def filled(value):
    model = torch.nn.Linear(2, 1)
    with torch.no_grad():
        model.weight.fill_(value)
        model.bias.fill_(value)
    return model


def scenario_policy_size_based_min_num_params_3():
    return matched(
        FullyShardedDataParallelPlugin(fsdp_version=2, auto_wrap_policy="size_based_wrap", min_num_params=3)
    )


def scenario_policy_size_based_min_num_params_15():
    return matched(
        FullyShardedDataParallelPlugin(fsdp_version=2, auto_wrap_policy="size_based_wrap", min_num_params=15)
    )


def scenario_policy_transformer_based_class_linear():
    return matched(
        FullyShardedDataParallelPlugin(
            fsdp_version=2, auto_wrap_policy="transformer_based_wrap", transformer_cls_names_to_wrap=["Linear"]
        )
    )


def scenario_policy_transformer_based_root_class_net():
    return matched(
        FullyShardedDataParallelPlugin(
            fsdp_version=2, auto_wrap_policy="transformer_based_wrap", transformer_cls_names_to_wrap=["Net"]
        )
    )


def scenario_policy_transformer_based_empty_name_list():
    return matched(
        FullyShardedDataParallelPlugin(
            fsdp_version=2, auto_wrap_policy="transformer_based_wrap", transformer_cls_names_to_wrap=[]
        )
    )


def scenario_policy_transformer_based_missing_class_name():
    return matched(
        FullyShardedDataParallelPlugin(
            fsdp_version=2, auto_wrap_policy="transformer_based_wrap", transformer_cls_names_to_wrap=["Missing"]
        )
    )


def scenario_policy_no_wrap():
    return matched(FullyShardedDataParallelPlugin(fsdp_version=2, auto_wrap_policy="NO_WRAP"))


def scenario_save_full_state_dict_model_index_0_then_5(tmp_path):
    accelerator = Accelerator(cpu=True)
    plugin = FullyShardedDataParallelPlugin(fsdp_version=2, state_dict_type="FULL_STATE_DICT")
    save_fsdp_model(plugin, accelerator, filled(0.5), str(tmp_path))
    save_fsdp_model(plugin, accelerator, filled(0.5), str(tmp_path), model_index=5)
    return sorted(os.listdir(tmp_path))


def scenario_per_rank_model_files_index_0_and_5(tmp_path):
    accelerator = Accelerator(cpu=True)
    plugin = FullyShardedDataParallelPlugin(fsdp_version=2, state_dict_type="SHARDED_STATE_DICT")
    save_fsdp_model(plugin, accelerator, filled(0.5), str(tmp_path), use_dcp=False)
    save_fsdp_model(plugin, accelerator, filled(0.5), str(tmp_path), model_index=5, use_dcp=False)
    return sorted(os.listdir(tmp_path))


def scenario_full_state_dict_round_trip_values(tmp_path):
    accelerator = Accelerator(cpu=True)
    plugin = FullyShardedDataParallelPlugin(fsdp_version=2, state_dict_type="FULL_STATE_DICT")
    save_fsdp_model(plugin, accelerator, filled(0.5), str(tmp_path))
    target = filled(0.0)
    result = load_fsdp_model(plugin, accelerator, target, str(tmp_path))
    return [
        list(result.missing_keys),
        list(result.unexpected_keys),
        target.weight.detach().tolist(),
        target.bias.detach().tolist(),
    ]


def scenario_save_optimizer_full_and_per_rank_file_names(tmp_path):
    accelerator = Accelerator(cpu=True)
    model = filled(1.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    full = FullyShardedDataParallelPlugin(fsdp_version=2, state_dict_type="FULL_STATE_DICT")
    sharded = FullyShardedDataParallelPlugin(fsdp_version=2, state_dict_type="SHARDED_STATE_DICT")
    save_fsdp_optimizer(full, accelerator, optimizer, model, str(tmp_path), optimizer_index=1)
    save_fsdp_optimizer(sharded, accelerator, optimizer, model, str(tmp_path), optimizer_index=1, use_dcp=False)
    return sorted(os.listdir(tmp_path))
