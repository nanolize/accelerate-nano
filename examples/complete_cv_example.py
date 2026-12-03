# Copyright 2021 The HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.
import argparse
import os
import sys

import numpy as np
import torch

from accelerate import Accelerator, DataLoaderConfiguration


sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # the shared helpers live beside this file
from checkpoint_utils import parse_checkpointing_steps, resume, save_checkpoint  # noqa: E402
from cv_example import evaluate_epoch, list_images, prepare_training, train_step  # noqa: E402


def training_function(config, args):
    tracking = {"log_with": "all", "project_dir": args.project_dir} if args.with_tracking else {}
    accelerator = Accelerator(
        cpu=args.cpu,
        mixed_precision=args.mixed_precision,
        dataloader_config=DataLoaderConfiguration(use_stateful_dataloader=args.use_stateful_dataloader),
        **tracking,
    )
    seed = int(config["seed"])
    checkpointing_steps = parse_checkpointing_steps(args.checkpointing_steps)
    if args.with_tracking:
        accelerator.init_trackers(os.path.split(__file__)[-1].split(".")[0], config)

    file_names, label_to_id = list_images(args.data_dir)

    np.random.seed(seed)
    torch.manual_seed(seed)
    device_module = getattr(torch, accelerator.device.type, None)
    if device_module is not None and hasattr(device_module, "manual_seed_all"):
        device_module.manual_seed_all(seed)

    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler, normalize = prepare_training(
        accelerator, config, file_names, label_to_id
    )

    overall_step = 0
    starting_epoch = 0
    resume_step = None
    if args.resume_from_checkpoint:
        starting_epoch, resume_step = resume(accelerator, args.resume_from_checkpoint, len(train_dataloader))

    for epoch in range(starting_epoch, int(config["num_epochs"])):
        model.train()
        total_loss = 0
        active_dataloader = train_dataloader
        if epoch == starting_epoch and resume_step is not None:
            active_dataloader = accelerator.skip_first_batches(train_dataloader, resume_step)
            overall_step += resume_step
        for batch in active_dataloader:
            loss = train_step(accelerator, model, optimizer, lr_scheduler, normalize, batch)
            if args.with_tracking:
                total_loss += loss.detach().float()
            overall_step += 1
            if isinstance(checkpointing_steps, int) and overall_step % checkpointing_steps == 0:
                save_checkpoint(accelerator, args.output_dir, f"step_{overall_step}")

        eval_metric = evaluate_epoch(accelerator, model, eval_dataloader, normalize, epoch)
        if args.with_tracking:
            accelerator.log(
                {
                    "accuracy": 100 * eval_metric,
                    "train_loss": total_loss.item() / len(train_dataloader),
                    "epoch": epoch,
                },
                step=overall_step,
            )
        if checkpointing_steps == "epoch":
            save_checkpoint(accelerator, args.output_dir, f"epoch_{epoch}")

    accelerator.end_training()


def main():
    parser = argparse.ArgumentParser(description="Simple example of training script.")
    parser.add_argument("--data_dir", required=True, help="The data folder on disk.")
    parser.add_argument("--fp16", action="store_true", help="If passed, will use FP16 training.")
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
    config = {"lr": 3e-2, "num_epochs": 3, "seed": 42, "batch_size": 64, "image_size": 224}
    training_function(config, args)


if __name__ == "__main__":
    main()
