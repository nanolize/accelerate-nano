"""The files Accelerator.save_state writes and Accelerator.load_state reads, on the CPU."""
import os

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from accelerate import Accelerator
from accelerate.test_utils.testing import AccelerateTestCase
from accelerate.utils import ProjectConfiguration


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    monkeypatch.delenv("ACCELERATE_MIXED_PRECISION", raising=False)
    yield
    # The public test case resets the shared accelerator state when it is torn down.
    AccelerateTestCase().tearDown()


class Counter:
    def __init__(self, count=0):
        self.count = count

    def state_dict(self):
        return {"count": self.count}

    def load_state_dict(self, state):
        self.count = state["count"]


def components():
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    loader = DataLoader(TensorDataset(torch.arange(4.0)), batch_size=2, shuffle=True)
    return model, optimizer, scheduler, loader


def test_save_state_writes_the_fixed_names(tmp_path):
    accelerator = Accelerator(cpu=True)
    accelerator.prepare(*components())
    accelerator.register_for_checkpointing(Counter(3))
    target = str(tmp_path / "state")
    accelerator.save_state(target)
    assert sorted(os.listdir(target)) == [
        "custom_checkpoint_0.pkl",
        "model.safetensors",
        "optimizer.bin",
        "random_states_0.pkl",
        "scheduler.bin",
    ]


def test_save_state_numbers_further_objects(tmp_path):
    accelerator = Accelerator(cpu=True)
    accelerator.prepare(*components())
    accelerator.prepare(*components())
    accelerator.register_for_checkpointing(Counter(1), Counter(2))
    target = str(tmp_path / "state")
    accelerator.save_state(target)
    assert sorted(os.listdir(target)) == [
        "custom_checkpoint_0.pkl",
        "custom_checkpoint_1.pkl",
        "model.safetensors",
        "model_1.safetensors",
        "optimizer.bin",
        "optimizer_1.bin",
        "random_states_0.pkl",
        "scheduler.bin",
        "scheduler_1.bin",
    ]


def test_save_state_without_safe_serialization(tmp_path):
    accelerator = Accelerator(cpu=True)
    accelerator.prepare(torch.nn.Linear(2, 1), torch.nn.Linear(2, 1))
    target = str(tmp_path / "state")
    accelerator.save_state(target, safe_serialization=False)
    assert sorted(os.listdir(target)) == ["pytorch_model.bin", "pytorch_model_1.bin", "random_states_0.pkl"]


def test_save_state_of_nothing_prepared(tmp_path):
    accelerator = Accelerator(cpu=True)
    target = str(tmp_path / "state")
    accelerator.save_state(target)
    assert os.listdir(target) == ["random_states_0.pkl"]


def test_load_state_restores_what_was_saved(tmp_path):
    accelerator = Accelerator(cpu=True)
    model, optimizer, scheduler, loader = accelerator.prepare(*components())
    counter = Counter(3)
    accelerator.register_for_checkpointing(counter)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0, 2.0]]))
        model.bias.fill_(3.0)
    target = str(tmp_path / "state")
    accelerator.save_state(target)

    with torch.no_grad():
        model.weight.fill_(9.0)
        model.bias.fill_(9.0)
    optimizer.step()
    scheduler.step()
    counter.count = 8
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.25)

    accelerator.load_state(target)
    assert model.weight.tolist() == [[1.0, 2.0]]
    assert model.bias.tolist() == [3.0]
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.5)
    assert counter.count == 3


def test_load_state_of_a_missing_directory(tmp_path):
    accelerator = Accelerator(cpu=True)
    missing = str(tmp_path / "missing")
    with pytest.raises(ValueError) as error:
        accelerator.load_state(missing)
    assert str(error.value) == f"Tried to find {missing} but folder does not exist"


def test_load_state_without_a_directory_needs_automatic_naming():
    accelerator = Accelerator(cpu=True)
    with pytest.raises(ValueError) as error:
        accelerator.load_state()
    assert str(error.value) == "No input_dir provided and automatic checkpoint naming is disabled."


def test_register_for_checkpointing_refuses_objects_without_a_state():
    accelerator = Accelerator(cpu=True)
    with pytest.raises(ValueError) as error:
        accelerator.register_for_checkpointing(Counter(), 5)
    assert str(error.value).startswith(
        "All `objects` must include a `state_dict` and `load_state_dict` function to be stored. "
        "The following inputs are invalid:\n\t- Item at index 0, "
    )


def test_automatic_checkpoint_naming_counts_and_keeps_the_newest(tmp_path):
    project = str(tmp_path)
    config = ProjectConfiguration(project_dir=project, automatic_checkpoint_naming=True, total_limit=2)
    accelerator = Accelerator(cpu=True, project_config=config)
    model = accelerator.prepare(torch.nn.Linear(2, 1))
    checkpoints = os.path.join(project, "checkpoints")

    with torch.no_grad():
        model.weight.fill_(0.0)
    accelerator.save_state()
    assert os.listdir(checkpoints) == ["checkpoint_0"]
    assert sorted(os.listdir(os.path.join(checkpoints, "checkpoint_0"))) == [
        "model.safetensors",
        "random_states_0.pkl",
    ]
    assert accelerator.save_iteration == 1

    with torch.no_grad():
        model.weight.fill_(1.0)
    accelerator.save_state()
    assert sorted(os.listdir(checkpoints)) == ["checkpoint_0", "checkpoint_1"]

    with torch.no_grad():
        model.weight.fill_(2.0)
    accelerator.save_state()
    assert sorted(os.listdir(checkpoints)) == ["checkpoint_1", "checkpoint_2"]
    assert accelerator.save_iteration == 3

    with torch.no_grad():
        model.weight.fill_(7.0)
    accelerator.load_state()
    assert model.weight.tolist() == [[2.0, 2.0]]
    accelerator.load_state(os.path.join(checkpoints, "checkpoint_1"))
    assert model.weight.tolist() == [[1.0, 1.0]]


def test_automatic_checkpoint_naming_refuses_an_existing_iteration(tmp_path):
    project = str(tmp_path)
    config = ProjectConfiguration(project_dir=project, automatic_checkpoint_naming=True)
    accelerator = Accelerator(cpu=True, project_config=config)
    existing = os.path.join(project, "checkpoints", "checkpoint_0")
    os.makedirs(existing)
    with pytest.raises(ValueError) as error:
        accelerator.save_state()
    assert str(error.value) == (
        f"Checkpoint directory {existing} (0) already exists. "
        "Please manually override `self.save_iteration` with what iteration to start with."
    )
