# Copyright 2021 The HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.
import argparse
import sys
from pathlib import Path

import evaluate
from transformers import set_seed

from accelerate import Accelerator, DistributedType


sys.path.append(str(Path(__file__).resolve().parents[1]))  # the shared helpers live in examples/nlp_example.py
from nlp_example import MOCKED, evaluate_epoch, feature_dataloaders, prepare_training  # noqa: E402


def training_function(config, args):
    if MOCKED:
        config["num_epochs"] = 2
    gradient_accumulation_steps = int(args.gradient_accumulation_steps)
    accelerator = Accelerator(
        cpu=args.cpu, mixed_precision=args.mixed_precision, gradient_accumulation_steps=gradient_accumulation_steps
    )
    if accelerator.distributed_type == DistributedType.XLA and gradient_accumulation_steps > 1:
        raise NotImplementedError(
            "Gradient accumulation on TPUs is currently not supported. Pass `gradient_accumulation_steps=1`"
        )
    metric = evaluate.load("glue", "mrpc")

    set_seed(int(config["seed"]))
    train_dataloader, eval_dataloader = feature_dataloaders(accelerator, int(config["batch_size"]))
    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = prepare_training(
        accelerator, config, train_dataloader, eval_dataloader
    )

    for epoch in range(int(config["num_epochs"])):
        model.train()
        for batch in train_dataloader:
            batch.to(accelerator.device)
            # Inside this block the optimizer and scheduler only really step once every
            # `gradient_accumulation_steps` batches, and the loss is scaled accordingly.
            with accelerator.accumulate(model):
                loss = model(**batch).loss
                accelerator.backward(loss)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
        evaluate_epoch(accelerator, model, eval_dataloader, metric, epoch)
    accelerator.end_training()


def main():
    parser = argparse.ArgumentParser(description="Simple example of training script.")
    parser.add_argument(
        "--mixed_precision",
        choices=["no", "fp16", "bf16", "fp8"],
        help="Whether to use mixed precision. Choosebetween fp16 and bf16 (bfloat16). Bf16 requires PyTorch >= 1.10.and an Nvidia Ampere GPU.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="The number of minibatches to be ran before gradients are accumulated.",
    )
    parser.add_argument("--cpu", action="store_true", help="If passed, will train on the CPU.")
    args = parser.parse_args()
    config = {"lr": 2e-5, "num_epochs": 3, "seed": 42, "batch_size": 16}
    training_function(config, args)


if __name__ == "__main__":
    main()
