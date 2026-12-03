# Copyright 2021 The HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.
import argparse
import os
import sys
from pathlib import Path

import evaluate
from transformers import set_seed

from accelerate import Accelerator


sys.path.append(str(Path(__file__).resolve().parents[1]))  # the shared helpers live in examples/nlp_example.py
from nlp_example import MOCKED, evaluate_epoch, feature_dataloaders, prepare_training, split_batch_size, train_step  # noqa: E402


def training_function(config, args):
    if MOCKED:
        config["num_epochs"] = 2
    # "all" picks up every tracker installed in the environment.
    tracking = {"log_with": "all", "project_dir": args.project_dir} if args.with_tracking else {}
    accelerator = Accelerator(cpu=args.cpu, mixed_precision=args.mixed_precision, **tracking)
    batch_size = int(config["batch_size"])

    set_seed(int(config["seed"]))
    train_dataloader, eval_dataloader = feature_dataloaders(accelerator, batch_size)
    metric = evaluate.load("glue", "mrpc")
    gradient_accumulation_steps = split_batch_size(accelerator, batch_size)[1]
    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = prepare_training(
        accelerator, config, train_dataloader, eval_dataloader, gradient_accumulation_steps
    )

    if args.with_tracking:
        accelerator.init_trackers(os.path.split(__file__)[-1].split(".")[0], config)

    for epoch in range(int(config["num_epochs"])):
        model.train()
        total_loss = 0
        for step, batch in enumerate(train_dataloader):
            loss = train_step(accelerator, model, optimizer, lr_scheduler, batch, step, gradient_accumulation_steps)
            if args.with_tracking:
                total_loss += loss.detach().float()

        eval_metric = evaluate_epoch(accelerator, model, eval_dataloader, metric, epoch)
        if args.with_tracking:
            accelerator.log(
                {
                    "accuracy": eval_metric["accuracy"],
                    "f1": eval_metric["f1"],
                    "train_loss": total_loss.item() / len(train_dataloader),
                    "epoch": epoch,
                },
                step=epoch,
            )

    accelerator.end_training()


def main():
    parser = argparse.ArgumentParser(description="Simple example of training script.")
    parser.add_argument(
        "--mixed_precision",
        choices=["no", "fp16", "bf16", "fp8"],
        help="Whether to use mixed precision. Choosebetween fp16 and bf16 (bfloat16). Bf16 requires PyTorch >= 1.10.and an Nvidia Ampere GPU.",
    )
    parser.add_argument("--cpu", action="store_true", help="If passed, will train on the CPU.")
    parser.add_argument(
        "--with_tracking",
        action="store_true",
        help="Whether to load in all available experiment trackers from the environment and use them for logging.",
    )
    parser.add_argument(
        "--project_dir",
        default="logs",
        help="Location on where to store experiment tracking logs` and relevent project information",
    )
    args = parser.parse_args()
    config = {"lr": 2e-5, "num_epochs": 3, "seed": 42, "batch_size": 16}
    training_function(config, args)


if __name__ == "__main__":
    main()
