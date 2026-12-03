"""
Checks that `accelerate` trains as well as raw Transformer Engine with FP8 under DeepSpeed, for every ZeRO stage.
"""

import deepspeed
import torch
import transformer_engine.pytorch as te
from fp8_utils import (
    MODEL_NAME,
    assert_same_results,
    convert_to_te,
    deepspeed_config,
    get_training_utilities,
    recipe_handlers,
    train_deepspeed,
)

from accelerate import Accelerator, DeepSpeedPlugin
from accelerate.state import AcceleratorState
from accelerate.utils import set_seed


def train_baseline(zero_stage: int = 1):
    set_seed(42)
    accelerator = Accelerator()
    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = get_training_utilities(
        MODEL_NAME, accelerator=accelerator
    )
    fp8_recipe = convert_to_te(model, optimizer)
    model, optimizer, _, _ = deepspeed.initialize(
        model=model, optimizer=optimizer, config_params=deepspeed_config(zero_stage, 16)
    )

    def forward(batch):
        with te.fp8_autocast(enabled=True, fp8_recipe=fp8_recipe):
            return model(**batch)

    def update(loss):
        model.backward(loss)
        model.step()
        for _ in range(accelerator.num_processes):
            lr_scheduler.step()

    return train_deepspeed(model, train_dataloader, eval_dataloader, accelerator, update, epochs=2, forward=forward)


def train_integration(zero_stage: int = 1):
    set_seed(42)
    AcceleratorState._reset_state(True)
    accelerator = Accelerator(
        mixed_precision="fp8",
        kwargs_handlers=recipe_handlers(),
        deepspeed_plugin=DeepSpeedPlugin(zero_stage=zero_stage, zero3_init_flag=zero_stage == 3),
    )
    accelerator.state.deepspeed_plugin.deepspeed_config["train_micro_batch_size_per_gpu"] = 16
    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = get_training_utilities(
        MODEL_NAME, accelerator=accelerator
    )
    model, optimizer, lr_scheduler = accelerator.prepare(model, optimizer, lr_scheduler)

    def update(loss):
        accelerator.backward(loss)
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()

    return train_deepspeed(model, train_dataloader, eval_dataloader, accelerator, update, epochs=2)


if __name__ == "__main__":
    for zero_stage in [1, 2, 3]:
        assert_same_results(train_baseline(zero_stage), train_integration(zero_stage), f"ZERO stage {zero_stage}: ")
        torch.distributed.destroy_process_group()
