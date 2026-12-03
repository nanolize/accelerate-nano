"""
Checks that `accelerate` trains as well as raw `torchao` with FP8 under FSDP.
"""

import torch
from fp8_utils import (
    MODEL_NAME,
    assert_same_results,
    convert_to_float8,
    fsdp_plugin,
    get_training_utilities,
    to_fsdp,
    train_and_evaluate,
    train_distributed_integration,
)

from accelerate import Accelerator
from accelerate.state import AcceleratorState
from accelerate.utils import AORecipeKwargs, set_seed


def train_baseline():
    set_seed(42)
    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = get_training_utilities(MODEL_NAME)
    accelerator = Accelerator()
    device = accelerator.device
    model.to(device)
    convert_to_float8(model)
    model = to_fsdp(model)

    def step(batch):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            loss = model(**batch.to(device)).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        lr_scheduler.step()

    return train_and_evaluate(model, train_dataloader, eval_dataloader, step, accelerator)


def train_integration():
    AcceleratorState._reset_state(True)
    return train_distributed_integration(
        Accelerator(mixed_precision="fp8", fsdp_plugin=fsdp_plugin(), kwargs_handlers=[AORecipeKwargs()])
    )


if __name__ == "__main__":
    assert_same_results(train_baseline(), train_integration())
    torch.distributed.destroy_process_group()
