# Copyright 2024 The HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.
import argparse
import sys
from pathlib import Path

import evaluate
from transformers import set_seed

from accelerate import Accelerator
from accelerate.utils import ProfileKwargs


sys.path.append(str(Path(__file__).resolve().parents[1]))  # the shared helpers live in examples/nlp_example.py
from nlp_example import MOCKED, evaluate_epoch, feature_dataloaders, prepare_training  # noqa: E402


def training_function(config, args):
    if MOCKED:
        config["num_epochs"] = 2
    profile_kwargs = ProfileKwargs(
        record_shapes=args.record_shapes,
        profile_memory=args.profile_memory,
        with_flops=args.with_flops,
        output_trace_dir=args.output_trace_dir,
    )
    accelerator = Accelerator(cpu=args.cpu, mixed_precision=args.mixed_precision, kwargs_handlers=[profile_kwargs])
    metric = evaluate.load("glue", "mrpc")

    set_seed(int(config["seed"]))
    train_dataloader, eval_dataloader = feature_dataloaders(accelerator, int(config["batch_size"]))
    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = prepare_training(
        accelerator, config, train_dataloader, eval_dataloader
    )

    for epoch in range(int(config["num_epochs"])):
        model.train()
        with accelerator.profile() as prof:
            for batch in train_dataloader:
                batch.to(accelerator.device)
                with accelerator.accumulate(model):
                    loss = model(**batch).loss
                    accelerator.backward(loss)
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()
        accelerator.print(
            prof.key_averages().table(
                sort_by="self_cpu_time_total" if args.cpu else f"self_{accelerator.device.type}_time_total",
                row_limit=-1,
            )
        )
        evaluate_epoch(accelerator, model, eval_dataloader, metric, epoch)
    accelerator.end_training()


def main():
    parser = argparse.ArgumentParser(description="Simple example of training script.")
    parser.add_argument(
        "--mixed_precision",
        choices=["no", "fp16", "bf16", "fp8"],
        help="Whether to use mixed precision. Choosebetween fp16 and bf16 (bfloat16). Bf16 requires PyTorch >= 1.10.and an Nvidia Ampere GPU or an Intel XPU.",
    )
    parser.add_argument("--record_shapes", action="store_true", help="If passed, will record shapes for profiling.")
    parser.add_argument("--profile_memory", action="store_true", help="If passed, will profile memory.")
    parser.add_argument("--with_flops", action="store_true", help="If passed, will profile flops.")
    parser.add_argument("--output_trace_dir", help="If passed, will save a json trace to the specified path.")
    parser.add_argument("--cpu", action="store_true", help="If passed, will train on the CPU.")
    args = parser.parse_args()
    config = {"lr": 2e-5, "num_epochs": 3, "seed": 42, "batch_size": 16}
    training_function(config, args)


if __name__ == "__main__":
    main()
