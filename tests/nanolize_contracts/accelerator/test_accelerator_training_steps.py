"""Gradient accumulation, backward, clipping, the trigger and prepare of an Accelerator on the CPU."""
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from accelerate import Accelerator
from accelerate.data_loader import DataLoaderShard
from accelerate.optimizer import AcceleratedOptimizer
from accelerate.scheduler import AcceleratedScheduler
from accelerate.test_utils.testing import AccelerateTestCase


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    monkeypatch.delenv("ACCELERATE_MIXED_PRECISION", raising=False)
    monkeypatch.delenv("ACCELERATE_GRADIENT_ACCUMULATION_STEPS", raising=False)
    yield
    # The public test case resets the shared accelerator state when it is torn down.
    AccelerateTestCase().tearDown()


def test_accumulate_syncs_every_nth_step():
    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=3)
    model = torch.nn.Linear(2, 1)
    assert accelerator.gradient_accumulation_steps == 3
    assert accelerator.sync_gradients is True
    seen = []
    for step in range(7):
        with accelerator.accumulate(model):
            seen.append(accelerator.sync_gradients)
    assert seen == [False, False, True, False, False, True, False]


def test_accumulate_with_one_step_always_syncs():
    accelerator = Accelerator(cpu=True)
    seen = []
    for step in range(3):
        with accelerator.accumulate():
            seen.append(accelerator.sync_gradients)
    assert seen == [True, True, True]


def test_accumulation_steps_can_be_changed():
    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=3)
    accelerator.gradient_accumulation_steps = 2
    assert accelerator.gradient_accumulation_steps == 2
    seen = []
    for step in range(4):
        with accelerator.accumulate():
            seen.append(accelerator.sync_gradients)
    assert seen == [False, True, False, True]


def test_sync_gradients_can_be_set():
    accelerator = Accelerator(cpu=True)
    accelerator.sync_gradients = False
    assert accelerator.sync_gradients is False
    accelerator.sync_gradients = True
    assert accelerator.sync_gradients is True


def test_backward_divides_the_loss_by_the_accumulation_steps():
    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=2)
    weight = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    accelerator.backward((weight * weight).sum())
    assert weight.grad.tolist() == pytest.approx([3.0, 4.0])
    # A second backward adds to the gradient that is already there.
    accelerator.backward((weight * weight).sum())
    assert weight.grad.tolist() == pytest.approx([6.0, 8.0])


def test_backward_without_accumulation_keeps_the_loss():
    accelerator = Accelerator(cpu=True)
    weight = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    accelerator.backward((weight * weight).sum())
    assert weight.grad.tolist() == pytest.approx([6.0, 8.0])


def test_clip_grad_norm_returns_the_norm_and_clips():
    accelerator = Accelerator(cpu=True)
    weight = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    accelerator.backward((weight * weight).sum() / 2)
    norm = accelerator.clip_grad_norm_([weight], 1.0)
    assert float(norm) == pytest.approx(5.0)
    assert weight.grad.tolist() == pytest.approx([0.6, 0.8], abs=1e-5)


def test_clip_grad_norm_leaves_a_small_gradient():
    accelerator = Accelerator(cpu=True)
    weight = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    accelerator.backward((weight * weight).sum() / 2)
    norm = accelerator.clip_grad_norm_(iter([weight]), 10.0)
    assert float(norm) == pytest.approx(5.0)
    assert weight.grad.tolist() == pytest.approx([3.0, 4.0])


def test_clip_grad_norm_with_another_norm_type():
    accelerator = Accelerator(cpu=True)
    weight = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    accelerator.backward((weight * weight).sum() / 2)
    norm = accelerator.clip_grad_norm_([weight], 3.5, norm_type=1)
    assert float(norm) == pytest.approx(7.0)
    assert weight.grad.tolist() == pytest.approx([1.5, 2.0], abs=1e-5)


def test_clip_grad_value_limits_each_entry():
    accelerator = Accelerator(cpu=True)
    weight = torch.nn.Parameter(torch.tensor([0.25, -4.0, 4.0]))
    accelerator.backward((weight * weight).sum() / 2)
    assert accelerator.clip_grad_value_([weight], 0.5) is None
    assert weight.grad.tolist() == pytest.approx([0.25, -0.5, 0.5])


def test_unscale_gradients_changes_nothing_without_mixed_precision():
    accelerator = Accelerator(cpu=True)
    model = torch.nn.Linear(2, 1)
    optimizer = accelerator.prepare(torch.optim.SGD(model.parameters(), lr=0.1))
    weight = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    accelerator.backward((weight * weight).sum())
    assert accelerator.unscale_gradients() is None
    assert accelerator.unscale_gradients(optimizer) is None
    assert weight.grad.tolist() == pytest.approx([6.0, 8.0])


def test_trigger_is_reported_once():
    accelerator = Accelerator(cpu=True)
    assert accelerator.check_trigger() is False
    accelerator.set_trigger()
    accelerator.set_trigger()
    assert accelerator.check_trigger() is True
    assert accelerator.check_trigger() is False
    accelerator.set_trigger()
    assert accelerator.check_trigger() is True


def test_prepare_wraps_optimizer_scheduler_and_dataloader():
    accelerator = Accelerator(cpu=True)
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    loader = DataLoader(TensorDataset(torch.arange(6.0).reshape(3, 2)), batch_size=2)
    prepared = accelerator.prepare(model, optimizer, scheduler, loader)
    assert len(prepared) == 4
    prepared_model, prepared_optimizer, prepared_scheduler, prepared_loader = prepared
    assert isinstance(prepared_model, torch.nn.Linear)
    assert isinstance(prepared_optimizer, AcceleratedOptimizer)
    assert isinstance(prepared_scheduler, AcceleratedScheduler)
    assert isinstance(prepared_loader, DataLoaderShard)
    assert [batch[0].tolist() for batch in prepared_loader] == [[[0.0, 1.0], [2.0, 3.0]], [[4.0, 5.0]]]


def test_prepare_of_one_object_returns_it_alone():
    accelerator = Accelerator(cpu=True)
    model = torch.nn.Linear(2, 1)
    optimizer = accelerator.prepare(torch.optim.SGD(model.parameters(), lr=0.1))
    assert isinstance(optimizer, AcceleratedOptimizer)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)


def test_prepare_methods_for_single_objects():
    accelerator = Accelerator(cpu=True)
    model = accelerator.prepare_model(torch.nn.Linear(2, 1))
    assert isinstance(model, torch.nn.Linear)
    assert next(model.parameters()).device.type == "cpu"
    optimizer = accelerator.prepare_optimizer(torch.optim.SGD(model.parameters(), lr=0.5))
    assert isinstance(optimizer, AcceleratedOptimizer)
    scheduler = accelerator.prepare_scheduler(torch.optim.lr_scheduler.StepLR(optimizer.optimizer, 1, gamma=0.5))
    assert isinstance(scheduler, AcceleratedScheduler)
    loader = accelerator.prepare_data_loader(DataLoader(TensorDataset(torch.tensor([1, 2, 3])), batch_size=2))
    assert isinstance(loader, DataLoaderShard)
    assert [batch[0].tolist() for batch in loader] == [[1, 2], [3]]


def test_training_step_updates_the_weights_and_steps_the_scheduler():
    accelerator = Accelerator(cpu=True)
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)
    with accelerator.accumulate(model):
        loss = model(torch.tensor([[2.0]])).sum()
        accelerator.backward(loss)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
    # weight = 1 - lr * d(2w)/dw = 1 - 0.5 * 2
    assert model.weight.item() == pytest.approx(0.0)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.25)
