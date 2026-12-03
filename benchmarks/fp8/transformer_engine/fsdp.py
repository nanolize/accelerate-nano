"""
Checks that `accelerate` trains as well as raw Transformer Engine with FP8 under FSDP.
"""

import torch
from fp8_utils import (
    assert_same_results,
    fsdp_plugin,
    recipe_handlers,
    to_fsdp,
    train_distributed_baseline,
    train_distributed_integration,
)

from accelerate import Accelerator
from accelerate.state import AcceleratorState


def train_baseline():
    return train_distributed_baseline(to_fsdp)


def train_integration():
    AcceleratorState._reset_state(True)
    accelerator = Accelerator(mixed_precision="fp8", fsdp_plugin=fsdp_plugin(), kwargs_handlers=recipe_handlers())
    return train_distributed_integration(accelerator, epochs=2)


if __name__ == "__main__":
    assert_same_results(train_baseline(), train_integration())
    torch.distributed.destroy_process_group()
