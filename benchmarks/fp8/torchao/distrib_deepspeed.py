"""
Checks that `accelerate` trains as well as raw `torchao` with FP8 under DeepSpeed, for every ZeRO stage.
"""

import deepspeed
import torch
from fp8_utils import (
    MODEL_NAME,
    assert_same_results,
    convert_to_float8,
    deepspeed_config,
    get_training_utilities,
    train_deepspeed,
)
from transformers.integrations import HfDeepSpeedConfig

from accelerate import Accelerator, DeepSpeedPlugin
from accelerate.state import AcceleratorState
from accelerate.utils import AORecipeKwargs, set_seed


def deepspeed_plugin(zero_stage):
    return DeepSpeedPlugin(
        hf_ds_config=HfDeepSpeedConfig(
            {
                "train_micro_batch_size_per_gpu": 16,
                "gradient_accumulation_steps": 1,
                "zero_optimization": {"stage": zero_stage},
            }
        )
    )


def train_baseline(zero_stage: int = 1):
    set_seed(42)
    accelerator = Accelerator(deepspeed_plugin=deepspeed_plugin(zero_stage))
    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = get_training_utilities(
        MODEL_NAME, accelerator=accelerator
    )
    convert_to_float8(model)
    model, optimizer, _, lr_scheduler = deepspeed.initialize(
        model=model, optimizer=optimizer, lr_scheduler=lr_scheduler, config_params=deepspeed_config(zero_stage, 32)
    )

    def update(loss):
        model.backward(loss)
        model.step()
        for _ in range(accelerator.num_processes):
            lr_scheduler.step()

    return train_deepspeed(model, train_dataloader, eval_dataloader, accelerator, update)


def train_integration(zero_stage: int = 1):
    set_seed(42)
    AcceleratorState._reset_state(True)
    accelerator = Accelerator(
        mixed_precision="fp8", kwargs_handlers=[AORecipeKwargs()], deepspeed_plugin=deepspeed_plugin(zero_stage)
    )
    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = get_training_utilities(
        MODEL_NAME, accelerator=accelerator
    )
    model, optimizer, lr_scheduler, train_dataloader, eval_dataloader = accelerator.prepare(
        model, optimizer, lr_scheduler, train_dataloader, eval_dataloader
    )

    def update(loss):
        accelerator.backward(loss)
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()

    return train_deepspeed(model, train_dataloader, eval_dataloader, accelerator, update)


if __name__ == "__main__":
    for zero_stage in [1, 2, 3]:
        assert_same_results(train_baseline(zero_stage), train_integration(zero_stage), f"ZERO stage {zero_stage}: ")
        AcceleratorState._reset_state(True)
    torch.distributed.destroy_process_group()
