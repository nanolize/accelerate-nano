# Copyright 2022 The HuggingFace Team. Licensed under the Apache License, Version 2.0.
import argparse
import sys
from pathlib import Path

import evaluate
from transformers import set_seed

from accelerate import Accelerator
from accelerate.utils import find_executable_batch_size


sys.path.append(str(Path(__file__).resolve().parents[1]))  # the shared helpers live in examples/nlp_example.py
from nlp_example import MOCKED, evaluate_epoch, feature_dataloaders, prepare_training  # noqa: E402


def training_function(config, args):
    if MOCKED:
        config["num_epochs"] = 2
    accelerator = Accelerator(cpu=args.cpu, mixed_precision=args.mixed_precision)
    observed_batch_size = int(config["batch_size"])
    metric = evaluate.load("glue", "mrpc")

    @find_executable_batch_size(starting_batch_size=observed_batch_size)
    def inner_training_loop(batch_size):
        accelerator.gradient_accumulation_steps = observed_batch_size // batch_size
        # Drop what a failed attempt left behind.
        accelerator.free_memory()

        set_seed(int(config["seed"]))
        train_dataloader, eval_dataloader = feature_dataloaders(accelerator, batch_size)
        model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = prepare_training(
            accelerator, config, train_dataloader, eval_dataloader
        )

        for epoch in range(int(config["num_epochs"])):
            model.train()
            for batch in train_dataloader:
                with accelerator.accumulate(model):
                    batch.to(accelerator.device)
                    loss = model(**batch).loss
                    accelerator.backward(loss)
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()
            evaluate_epoch(accelerator, model, eval_dataloader, metric, epoch)

    inner_training_loop()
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
    config = {"lr": 2e-5, "num_epochs": 3, "seed": 42, "batch_size": 256}
    training_function(config, args)


if __name__ == "__main__":
    main()
