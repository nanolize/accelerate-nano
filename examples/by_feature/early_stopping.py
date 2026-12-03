# Copyright 2021 The HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.
import argparse
import sys
from pathlib import Path

import evaluate
from transformers import set_seed

from accelerate import Accelerator


sys.path.append(str(Path(__file__).resolve().parents[1]))  # the shared helpers live in examples/nlp_example.py
from nlp_example import evaluate_epoch, get_dataloaders, prepare_training, split_batch_size, train_step  # noqa: E402


class EarlyStoppingCallback:
    def __init__(self, min_delta=0, patience=5):
        self.min_delta = min_delta
        self.patience = patience
        self.counter = 0
        self.lowest_loss = float("inf")

    def check_early_stopping(self, eval_loss):
        """True once the loss failed to improve by `min_delta` on `patience` consecutive calls."""
        if self.lowest_loss - eval_loss >= self.min_delta:
            self.lowest_loss = eval_loss
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


callback = EarlyStoppingCallback()


def training_function(config, args):
    accelerator = Accelerator(cpu=args.cpu, mixed_precision=args.mixed_precision)
    metric = evaluate.load("glue", "mrpc")
    batch_size, gradient_accumulation_steps = split_batch_size(accelerator, int(config["batch_size"]))

    set_seed(int(config["seed"]))
    train_dataloader, eval_dataloader = get_dataloaders(accelerator, batch_size)
    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = prepare_training(
        accelerator, config, train_dataloader, eval_dataloader, gradient_accumulation_steps
    )

    for epoch in range(int(config["num_epochs"])):
        model.train()
        for step, batch in enumerate(train_dataloader):
            loss = train_step(accelerator, model, optimizer, lr_scheduler, batch, step, gradient_accumulation_steps)
            if callback.check_early_stopping(loss.item()):
                accelerator.set_trigger()
            # True on every process as soon as any of them set the trigger.
            if accelerator.check_trigger():
                break
        evaluate_epoch(accelerator, model, eval_dataloader, metric, epoch)
    accelerator.end_training()


def main():
    parser = argparse.ArgumentParser(description="Simple example of training script.")
    parser.add_argument(
        "--mixed_precision",
        choices=["no", "fp16", "bf16", "fp8"],
        help="Whether to use mixed precision. Choosebetween fp16 and bf16 (bfloat16). Bf16 requires PyTorch >= 1.10.and an Nvidia Ampere GPU.",
    )
    parser.add_argument("--cpu", action="store_true", help="If passed, will train on the CPU.")
    args = parser.parse_args()
    config = {"lr": 2e-5, "num_epochs": 3, "seed": 42, "batch_size": 16}
    training_function(config, args)


if __name__ == "__main__":
    main()
