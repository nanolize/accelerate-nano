"""save/load of FSDP2 model and optimizer checkpoints on the processor, with plain modules."""

import os

import pytest
import torch

from accelerate import Accelerator
from accelerate.optimizer import AcceleratedOptimizer
from accelerate.utils import FullyShardedDataParallelPlugin, load_fsdp_model, save_fsdp_model
from accelerate.utils.fsdp_utils import load_fsdp_optimizer, save_fsdp_optimizer


def make_model(fill):
    model = torch.nn.Linear(2, 1)
    with torch.no_grad():
        model.weight.fill_(fill)
        model.bias.fill_(fill)
    return model


def make_plugin(state_dict_type):
    return FullyShardedDataParallelPlugin(fsdp_version=2, state_dict_type=state_dict_type)


def trained(lr=0.1):
    """A model of ones and its SGD optimizer after one step on an all-ones input."""
    model = make_model(1.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    return model, optimizer


def assert_restored(model, value):
    assert torch.equal(model.weight.detach(), torch.full((1, 2), value))
    assert torch.equal(model.bias.detach(), torch.full((1,), value))


def test_full_state_dict_model_round_trip(tmp_path):
    accelerator = Accelerator(cpu=True)
    plugin = make_plugin("FULL_STATE_DICT")
    out = tmp_path / "ckpt"

    assert save_fsdp_model(plugin, accelerator, make_model(0.5), str(out)) is None
    assert sorted(os.listdir(out)) == ["pytorch_model_fsdp.bin"]

    saved = torch.load(out / "pytorch_model_fsdp.bin", weights_only=True)
    assert sorted(saved) == ["bias", "weight"]
    assert torch.equal(saved["weight"], torch.full((1, 2), 0.5))
    assert torch.equal(saved["bias"], torch.full((1,), 0.5))

    target = make_model(0.0)
    result = load_fsdp_model(plugin, accelerator, target, str(out))
    assert list(result.missing_keys) == []
    assert list(result.unexpected_keys) == []
    assert_restored(target, 0.5)


def test_full_state_dict_model_index_names_the_file(tmp_path):
    accelerator = Accelerator(cpu=True)
    plugin = make_plugin("FULL_STATE_DICT")

    save_fsdp_model(plugin, accelerator, make_model(0.25), str(tmp_path), model_index=0)
    save_fsdp_model(plugin, accelerator, make_model(0.75), str(tmp_path), model_index=3)
    assert sorted(os.listdir(tmp_path)) == ["pytorch_model_fsdp.bin", "pytorch_model_fsdp_3.bin"]

    first, second = make_model(0.0), make_model(0.0)
    load_fsdp_model(plugin, accelerator, first, str(tmp_path))
    load_fsdp_model(plugin, accelerator, second, str(tmp_path), model_index=3)
    assert_restored(first, 0.25)
    assert_restored(second, 0.75)


def test_full_state_dict_ignores_use_dcp(tmp_path):
    accelerator = Accelerator(cpu=True)
    plugin = make_plugin("FULL_STATE_DICT")
    save_fsdp_model(plugin, accelerator, make_model(2.0), str(tmp_path), use_dcp=False)
    assert sorted(os.listdir(tmp_path)) == ["pytorch_model_fsdp.bin"]
    target = make_model(0.0)
    load_fsdp_model(plugin, accelerator, target, str(tmp_path), use_dcp=True)
    assert_restored(target, 2.0)


def test_full_state_dict_single_process_turns_off_cpu_offload_and_rank0_only(tmp_path):
    accelerator = Accelerator(cpu=True)
    assert accelerator.num_processes == 1

    plugin = make_plugin("FULL_STATE_DICT")
    assert plugin.state_dict_config.offload_to_cpu is True
    assert plugin.state_dict_config.rank0_only is True
    save_fsdp_model(plugin, accelerator, make_model(1.0), str(tmp_path))
    assert plugin.state_dict_config.offload_to_cpu is False
    assert plugin.state_dict_config.rank0_only is False

    plugin = make_plugin("FULL_STATE_DICT")
    load_fsdp_model(plugin, accelerator, make_model(0.0), str(tmp_path))
    assert plugin.state_dict_config.offload_to_cpu is False
    assert plugin.state_dict_config.rank0_only is False


def test_save_creates_missing_output_directories_and_overwrites(tmp_path):
    accelerator = Accelerator(cpu=True)
    plugin = make_plugin("FULL_STATE_DICT")
    out = tmp_path / "a" / "b"

    save_fsdp_model(plugin, accelerator, make_model(1.0), str(out))
    save_fsdp_model(plugin, accelerator, make_model(4.0), str(out))  # a second save replaces the first
    assert sorted(os.listdir(out)) == ["pytorch_model_fsdp.bin"]

    target = make_model(0.0)
    load_fsdp_model(plugin, accelerator, target, str(out))
    assert_restored(target, 4.0)


def test_sharded_model_per_rank_files_without_dcp(tmp_path):
    accelerator = Accelerator(cpu=True)
    plugin = make_plugin("SHARDED_STATE_DICT")

    assert save_fsdp_model(plugin, accelerator, make_model(0.5), str(tmp_path), use_dcp=False) is None
    save_fsdp_model(plugin, accelerator, make_model(1.5), str(tmp_path), model_index=2, use_dcp=False)
    assert sorted(os.listdir(tmp_path)) == ["pytorch_model_fsdp_0_rank0.bin", "pytorch_model_fsdp_2_rank0.bin"]

    saved = torch.load(tmp_path / "pytorch_model_fsdp_2_rank0.bin", weights_only=True)
    assert sorted(saved) == ["bias", "weight"]
    assert torch.equal(saved["weight"], torch.full((1, 2), 1.5))

    first, second = make_model(0.0), make_model(0.0)
    result = load_fsdp_model(plugin, accelerator, first, str(tmp_path), use_dcp=False)
    assert list(result.missing_keys) == []
    assert list(result.unexpected_keys) == []
    load_fsdp_model(plugin, accelerator, second, str(tmp_path), model_index=2, use_dcp=False)
    assert_restored(first, 0.5)
    assert_restored(second, 1.5)


def test_sharded_model_dcp_directory_round_trip(tmp_path):
    accelerator = Accelerator(cpu=True)
    plugin = make_plugin("SHARDED_STATE_DICT")

    assert save_fsdp_model(plugin, accelerator, make_model(0.5), str(tmp_path)) is None
    save_fsdp_model(plugin, accelerator, make_model(1.5), str(tmp_path), model_index=1)
    assert sorted(os.listdir(tmp_path)) == ["pytorch_model_fsdp_0", "pytorch_model_fsdp_1"]
    assert (tmp_path / "pytorch_model_fsdp_0").is_dir()
    assert len(os.listdir(tmp_path / "pytorch_model_fsdp_0")) > 0

    first, second = make_model(0.0), make_model(0.0)
    result = load_fsdp_model(plugin, accelerator, first, str(tmp_path))
    assert list(result.missing_keys) == []
    assert list(result.unexpected_keys) == []
    load_fsdp_model(plugin, accelerator, second, str(tmp_path), model_index=1)
    assert_restored(first, 0.5)
    assert_restored(second, 1.5)


def test_sharded_model_dcp_accepts_the_checkpoint_directory_itself(tmp_path):
    accelerator = Accelerator(cpu=True)
    plugin = make_plugin("SHARDED_STATE_DICT")
    save_fsdp_model(plugin, accelerator, make_model(3.0), str(tmp_path), model_index=1)

    target = make_model(0.0)
    load_fsdp_model(plugin, accelerator, target, str(tmp_path / "pytorch_model_fsdp_1"), model_index=1)
    assert_restored(target, 3.0)


def test_default_fsdp2_plugin_saves_sharded_with_dcp(tmp_path):
    accelerator = Accelerator(cpu=True)
    plugin = FullyShardedDataParallelPlugin(fsdp_version=2)
    save_fsdp_model(plugin, accelerator, make_model(1.0), str(tmp_path))
    assert sorted(os.listdir(tmp_path)) == ["pytorch_model_fsdp_0"]


@pytest.mark.parametrize(
    "state_dict_type, kwargs",
    [("FULL_STATE_DICT", {}), ("SHARDED_STATE_DICT", {"use_dcp": False})],
)
def test_load_model_from_a_directory_without_checkpoint(tmp_path, state_dict_type, kwargs):
    accelerator = Accelerator(cpu=True)
    plugin = make_plugin(state_dict_type)
    target = make_model(7.0)
    with pytest.raises(FileNotFoundError):
        load_fsdp_model(plugin, accelerator, target, str(tmp_path), **kwargs)
    assert_restored(target, 7.0)  # the model is left as it was


def test_per_rank_checkpoint_is_not_found_by_a_full_state_dict_load(tmp_path):
    accelerator = Accelerator(cpu=True)
    save_fsdp_model(make_plugin("SHARDED_STATE_DICT"), accelerator, make_model(1.0), str(tmp_path), use_dcp=False)
    with pytest.raises(FileNotFoundError):
        load_fsdp_model(make_plugin("FULL_STATE_DICT"), accelerator, make_model(0.0), str(tmp_path))


def test_load_model_with_other_keys_is_rejected(tmp_path):
    accelerator = Accelerator(cpu=True)
    plugin = make_plugin("FULL_STATE_DICT")
    save_fsdp_model(plugin, accelerator, make_model(1.0), str(tmp_path))
    with pytest.raises(RuntimeError):
        load_fsdp_model(plugin, accelerator, torch.nn.Sequential(torch.nn.Linear(2, 1)), str(tmp_path))


def test_full_state_dict_optimizer_file_and_content(tmp_path):
    accelerator = Accelerator(cpu=True)
    plugin = make_plugin("FULL_STATE_DICT")
    model, optimizer = trained()
    out = tmp_path / "new"

    assert save_fsdp_optimizer(plugin, accelerator, optimizer, model, str(out)) is None
    save_fsdp_optimizer(plugin, accelerator, optimizer, model, str(out), optimizer_index=2, use_dcp=False)
    assert sorted(os.listdir(out)) == ["optimizer.bin", "optimizer_2.bin"]

    for name in ("optimizer.bin", "optimizer_2.bin"):
        saved = torch.load(out / name, weights_only=True)
        # the state is keyed by the parameters' names in the model
        assert sorted(saved["state"]) == ["bias", "weight"]
        assert torch.equal(saved["state"]["weight"]["momentum_buffer"], torch.ones(1, 2))
        assert torch.equal(saved["state"]["bias"]["momentum_buffer"], torch.ones(1))
        assert len(saved["param_groups"]) == 1
        assert saved["param_groups"][0]["params"] == ["weight", "bias"]
        assert saved["param_groups"][0]["lr"] == pytest.approx(0.1)
        assert saved["param_groups"][0]["momentum"] == pytest.approx(0.9)


@pytest.mark.parametrize("wrapped", [False, True])
def test_sharded_optimizer_per_rank_round_trip_without_dcp(tmp_path, wrapped):
    accelerator = Accelerator(cpu=True)
    plugin = make_plugin("SHARDED_STATE_DICT")
    model, optimizer = trained(lr=0.1)
    to_save = AcceleratedOptimizer(optimizer) if wrapped else optimizer

    assert save_fsdp_optimizer(plugin, accelerator, to_save, model, str(tmp_path), use_dcp=False) is None
    save_fsdp_optimizer(plugin, accelerator, to_save, model, str(tmp_path), optimizer_index=1, use_dcp=False)
    assert sorted(os.listdir(tmp_path)) == ["optimizer_0_rank0.bin", "optimizer_1_rank0.bin"]

    fresh_model = make_model(0.0)
    fresh = torch.optim.SGD(fresh_model.parameters(), lr=0.5, momentum=0.9)
    to_load = AcceleratedOptimizer(fresh) if wrapped else fresh
    assert load_fsdp_optimizer(plugin, accelerator, to_load, fresh_model, str(tmp_path), use_dcp=False) is None

    assert fresh.param_groups[0]["lr"] == pytest.approx(0.1)
    assert torch.equal(fresh.state[fresh_model.weight]["momentum_buffer"], torch.ones(1, 2))
    assert torch.equal(fresh.state[fresh_model.bias]["momentum_buffer"], torch.ones(1))
    # the optimizer still drives the fresh model's own parameters
    assert len(fresh.param_groups[0]["params"]) == 2
    assert_restored(fresh_model, 0.0)


def test_sharded_optimizer_dcp_round_trip(tmp_path):
    accelerator = Accelerator(cpu=True)
    plugin = make_plugin("SHARDED_STATE_DICT")
    model, optimizer = trained(lr=0.1)

    assert save_fsdp_optimizer(plugin, accelerator, optimizer, model, str(tmp_path)) is None
    save_fsdp_optimizer(plugin, accelerator, optimizer, model, str(tmp_path), optimizer_index=4)
    assert sorted(os.listdir(tmp_path)) == ["optimizer_0", "optimizer_4"]
    assert (tmp_path / "optimizer_4").is_dir()
    assert len(os.listdir(tmp_path / "optimizer_4")) > 0

    fresh_model = make_model(0.0)
    fresh = torch.optim.SGD(fresh_model.parameters(), lr=0.5, momentum=0.9)
    assert load_fsdp_optimizer(plugin, accelerator, fresh, fresh_model, str(tmp_path)) is None
    assert fresh.param_groups[0]["lr"] == pytest.approx(0.1)
    assert torch.equal(fresh.state[fresh_model.weight]["momentum_buffer"], torch.ones(1, 2))
    assert torch.equal(fresh.state[fresh_model.bias]["momentum_buffer"], torch.ones(1))

    # the checkpoint directory itself is accepted as input_dir when its name matches the index
    other_model = make_model(0.0)
    other = torch.optim.SGD(other_model.parameters(), lr=0.5, momentum=0.9)
    load_fsdp_optimizer(plugin, accelerator, other, other_model, str(tmp_path / "optimizer_4"), optimizer_index=4)
    assert other.param_groups[0]["lr"] == pytest.approx(0.1)
    assert torch.equal(other.state[other_model.weight]["momentum_buffer"], torch.ones(1, 2))


def test_load_optimizer_from_a_directory_without_checkpoint(tmp_path):
    accelerator = Accelerator(cpu=True)
    model = make_model(0.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5, momentum=0.9)
    with pytest.raises(FileNotFoundError):
        load_fsdp_optimizer(
            make_plugin("SHARDED_STATE_DICT"), accelerator, optimizer, model, str(tmp_path), use_dcp=False
        )
    with pytest.raises(FileNotFoundError):
        load_fsdp_optimizer(make_plugin("FULL_STATE_DICT"), accelerator, optimizer, model, str(tmp_path))
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.5)


def test_saving_and_loading_do_not_step_a_wrapped_grad_scaler(tmp_path):
    accelerator = Accelerator(cpu=True)
    plugin = FullyShardedDataParallelPlugin(fsdp_version=2)

    def build(scaler_state=None):
        model = torch.nn.Linear(4, 4)
        scaler = torch.amp.GradScaler("cpu")
        if scaler_state is not None:
            scaler.load_state_dict(scaler_state)
        return model, AcceleratedOptimizer(torch.optim.AdamW(model.parameters()), scaler=scaler), scaler

    model, optimizer, scaler = build()
    scaler.scale(torch.zeros(()))  # a used scaler while the optimizer state is still empty
    expected = scaler.state_dict()
    save_fsdp_optimizer(plugin, accelerator, optimizer, model, str(tmp_path / "empty"))
    assert scaler.state_dict() == expected

    torch.manual_seed(0)
    model, optimizer, scaler = build()
    scaler.scale(model(torch.randn(2, 4)).sum()).backward()
    optimizer.step()
    expected = scaler.state_dict()
    save_fsdp_optimizer(plugin, accelerator, optimizer, model, str(tmp_path / "stepped"))
    model, optimizer, scaler = build(expected)
    load_fsdp_optimizer(plugin, accelerator, optimizer, model, str(tmp_path / "stepped"))
    assert scaler.state_dict() == expected
    assert len(optimizer.state) == 2  # the restored AdamW state of weight and bias
