# Copyright 2021 The HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.
import argparse
import sys
from pathlib import Path

import evaluate
from transformers import set_seed

from accelerate import Accelerator
from accelerate.utils import DDPCommunicationHookType, DistributedDataParallelKwargs


sys.path.append(str(Path(__file__).resolve().parents[1]))  # the shared helpers live in examples/nlp_example.py
from nlp_example import MOCKED, evaluate_epoch, feature_dataloaders, prepare_training  # noqa: E402


def training_function(config, args):
    if MOCKED:
        config["num_epochs"] = 2
    ddp_kwargs = DistributedDataParallelKwargs(
        comm_hook=DDPCommunicationHookType(args.ddp_comm_hook),
        comm_wrapper=DDPCommunicationHookType(args.ddp_comm_wrapper),
    )
    accelerator = Accelerator(cpu=args.cpu, mixed_precision=args.mixed_precision, kwargs_handlers=[ddp_kwargs])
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
        "--ddp_comm_hook",
        default="no",
        choices=["no", "fp16", "bf16", "power_sgd", "batched_power_sgd"],
        help="DDP Communication hook to use. Choose between `no`, `fp16`, `bf16`, `power_sgd`, and `batched_power_sgd`.",
    )
    parser.add_argument(
        "--ddp_comm_wrapper",
        default="no",
        choices=["no", "fp16", "bf16"],
        help="DDP Communication wrapper to use. Choose between `no`, `fp16`, and `bf16`.",
    )
    parser.add_argument("--cpu", action="store_true", help="If passed, will train on the CPU.")
    args = parser.parse_args()
    config = {"lr": 2e-5, "num_epochs": 3, "seed": 42, "batch_size": 16}
    training_function(config, args)


if __name__ == "__main__":
    main()
