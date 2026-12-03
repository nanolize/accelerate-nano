from functools import partial
from typing import Callable

import torch

from accelerate import Accelerator
from utils import parse_args, prepare_accelerate, prepare_torch


MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
LEARNING_RATE = 3e-5

CONFIG = {
    "model_name": MODEL_NAME,
    "learning_rate": LEARNING_RATE,
}

BEFORE_FIXED = "Optimizer Before FSDP (w/ fix)"
AFTER = "Optimizer After FSDP"
ACCELERATE = "Accelerate"

RUNS = {
    BEFORE_FIXED: partial(prepare_torch, post_shard_optimizer=False, apply_optimizer_fix=True),
    "Optimizer Before FSDP (w/o fix)": partial(prepare_torch, post_shard_optimizer=False, apply_optimizer_fix=False),
    AFTER: partial(prepare_torch, post_shard_optimizer=True),
    ACCELERATE: prepare_accelerate,
}


def train(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    train_dataloader: torch.utils.data.DataLoader,
    accelerator: Accelerator,
) -> torch.Tensor:
    "Returns the loss of every step."
    losses = []
    for batch in train_dataloader:
        optimizer.zero_grad()
        loss = model(**batch, use_cache=False).loss
        losses.append(loss.item())
        accelerator.backward(loss)
        optimizer.step()
    return torch.tensor(losses)


def evaluate(args, config: dict, init_fn: Callable, run_name: str) -> torch.Tensor:
    model, optimizer, dataloader, accelerator, memory_tracker = init_fn(args, config)
    loss = train(model, optimizer, dataloader, accelerator)
    memory_tracker.stop()
    accelerator.print(
        f"Results for {run_name} (rank 0):\n"
        f"Loss: {loss[-1].item()}\n"
        f"Peak Allocated Memory: {float(memory_tracker.peak_allocated_memory):.2f} MB\n"
        f"Peak Reserved Memory: {float(memory_tracker.peak_reserved_memory):.2f} MB\n"
        f"{'-' * 34}"
    )
    return loss


def main():
    args = parse_args()
    torch.use_deterministic_algorithms(True)
    results = {run_name: evaluate(args, CONFIG, init_fn, run_name) for run_name, init_fn in RUNS.items()}

    for actual, expected in ((AFTER, BEFORE_FIXED), (AFTER, ACCELERATE), (ACCELERATE, BEFORE_FIXED)):
        torch.testing.assert_close(
            results[actual], results[expected], msg=f"{actual} and {expected} should be the same"
        )

    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
