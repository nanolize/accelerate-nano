# Copyright 2022 The HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.
import argparse
import sys
from pathlib import Path

import evaluate
import torch
from transformers import set_seed

from accelerate import Accelerator


sys.path.append(str(Path(__file__).resolve().parents[1]))  # the shared helpers live in examples/nlp_example.py
from nlp_example import MOCKED, feature_dataloaders, prepare_training, split_batch_size, train_step  # noqa: E402


def training_function(config, args):
    if MOCKED:
        config["num_epochs"] = 2
    accelerator = Accelerator(cpu=args.cpu, mixed_precision=args.mixed_precision)
    metric = evaluate.load("glue", "mrpc")
    batch_size, gradient_accumulation_steps = split_batch_size(accelerator, int(config["batch_size"]))

    set_seed(int(config["seed"]))
    train_dataloader, eval_dataloader = feature_dataloaders(accelerator, batch_size)
    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = prepare_training(
        accelerator, config, train_dataloader, eval_dataloader, gradient_accumulation_steps
    )

    for epoch in range(int(config["num_epochs"])):
        model.train()
        for step, batch in enumerate(train_dataloader):
            train_step(accelerator, model, optimizer, lr_scheduler, batch, step, gradient_accumulation_steps)

        model.eval()
        samples_seen = 0
        for step, batch in enumerate(eval_dataloader):
            batch.to(accelerator.device)
            with torch.no_grad():
                outputs = model(**batch)
            predictions, references = accelerator.gather((outputs.logits.argmax(dim=-1), batch["labels"]))
            if accelerator.use_distributed:
                if step == len(eval_dataloader) - 1:
                    # The last gathered batch repeats samples to fill every process: keep only the unseen ones.
                    remaining = len(eval_dataloader.dataset) - samples_seen
                    predictions = predictions[:remaining]
                    references = references[:remaining]
                else:
                    samples_seen += references.shape[0]
            metric.add_batch(predictions=predictions, references=references)

        accelerator.print(f"epoch {epoch}:", metric.compute())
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
