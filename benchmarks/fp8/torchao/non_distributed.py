"""
Checks that `accelerate` trains as well as raw `torchao` with FP8 on a single GPU.
"""

import torch
from fp8_utils import (
    MODEL_NAME,
    assert_same_results,
    convert_to_float8,
    get_training_utilities,
    train_and_evaluate,
)

from accelerate import Accelerator
from accelerate.state import AcceleratorState
from accelerate.utils import AORecipeKwargs, set_seed


def train_baseline():
    set_seed(42)
    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = get_training_utilities(MODEL_NAME)
    device = Accelerator().device
    model.to(device)
    convert_to_float8(model)

    def step(batch):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            model(**batch).loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        lr_scheduler.step()

    return train_and_evaluate(model, train_dataloader, eval_dataloader, step)


def train_integration():
    set_seed(42)
    accelerator = Accelerator(mixed_precision="fp8", kwargs_handlers=[AORecipeKwargs()])
    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = get_training_utilities(
        MODEL_NAME, accelerator=accelerator
    )
    model = accelerator.prepare(model)

    def step(batch):
        model(**batch).loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        lr_scheduler.step()

    return train_and_evaluate(model, train_dataloader, eval_dataloader, step)


if __name__ == "__main__":
    baseline = train_baseline()
    AcceleratorState._reset_state(True)
    assert_same_results(baseline, train_integration())
