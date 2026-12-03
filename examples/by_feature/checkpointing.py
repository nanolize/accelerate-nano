# Copyright 2021 The HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.
import argparse
import sys
from pathlib import Path

import evaluate

from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import set_seed


sys.path.append(str(Path(__file__).resolve().parents[1]))  # the shared helpers live in examples/
from checkpoint_utils import parse_checkpointing_steps, resume, save_checkpoint  # noqa: E402
from nlp_example import MOCKED, evaluate_epoch, feature_dataloaders, prepare_training, split_batch_size, train_step  # noqa: E402


def training_function(config, args):
    if MOCKED:
        config["num_epochs"] = 2
    accelerator = Accelerator(
        cpu=args.cpu,
        mixed_precision=args.mixed_precision,
        dataloader_config=DataLoaderConfiguration(use_stateful_dataloader=args.use_stateful_dataloader),
    )
    checkpointing_steps = parse_checkpointing_steps(args.checkpointing_steps)
    batch_size = int(config["batch_size"])

    set_seed(int(config["seed"]))
    train_dataloader, eval_dataloader = feature_dataloaders(accelerator, batch_size)
    metric = evaluate.load("glue", "mrpc")
    gradient_accumulation_steps = split_batch_size(accelerator, batch_size)[1]
    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = prepare_training(
        accelerator, config, train_dataloader, eval_dataloader, gradient_accumulation_steps
    )

    overall_step = 0
    starting_epoch = 0
    resume_step = None
    if args.resume_from_checkpoint:
        starting_epoch, resume_step = resume(accelerator, args.resume_from_checkpoint, len(train_dataloader))

    for epoch in range(starting_epoch, int(config["num_epochs"])):
        model.train()
        active_dataloader = train_dataloader
        if epoch == starting_epoch and resume_step is not None:
            # A stateful dataloader restores its own position.
            if not args.use_stateful_dataloader:
                active_dataloader = accelerator.skip_first_batches(train_dataloader, resume_step)
            overall_step += resume_step
        for step, batch in enumerate(active_dataloader):
            train_step(accelerator, model, optimizer, lr_scheduler, batch, step, gradient_accumulation_steps)
            overall_step += 1
            if isinstance(checkpointing_steps, int) and overall_step % checkpointing_steps == 0:
                save_checkpoint(accelerator, args.output_dir, f"step_{overall_step}")

        evaluate_epoch(accelerator, model, eval_dataloader, metric, epoch)
        if checkpointing_steps == "epoch":
            save_checkpoint(accelerator, args.output_dir, f"epoch_{epoch}")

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
        "--checkpointing_steps",
        help="Whether the various states should be saved at the end of every n steps, or 'epoch' for each epoch.",
    )
    parser.add_argument(
        "--output_dir",
        default=".",
        help="Optional save directory where all checkpoint folders will be stored. Default is the current working directory.",
    )
    parser.add_argument("--resume_from_checkpoint", help="If the training should continue from a checkpoint folder.")
    parser.add_argument(
        "--use_stateful_dataloader",
        action="store_true",
        help="If the dataloader should be a resumable stateful dataloader.",
    )
    args = parser.parse_args()
    config = {"lr": 2e-5, "num_epochs": 3, "seed": 42, "batch_size": 16}
    training_function(config, args)


if __name__ == "__main__":
    main()
