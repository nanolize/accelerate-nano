# Copyright 2024 The HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.
import argparse
import sys
from pathlib import Path

import evaluate
from transformers import AutoModelForSequenceClassification, set_seed

from accelerate import Accelerator
from accelerate.utils import is_schedulefree_available


if is_schedulefree_available():
    import schedulefree
else:
    raise ImportError(
        "This example requires the `schedulefree` library. Please install it with `pip install schedulefree`"
    )

sys.path.append(str(Path(__file__).resolve().parents[1]))  # the shared helpers live in examples/nlp_example.py
from nlp_example import evaluate_epoch, feature_dataloaders, split_batch_size, train_step  # noqa: E402


def training_function(config, args):
    accelerator = Accelerator(cpu=args.cpu, mixed_precision=args.mixed_precision)
    metric = evaluate.load("glue", "mrpc")
    batch_size, gradient_accumulation_steps = split_batch_size(accelerator, int(config["batch_size"]))

    set_seed(int(config["seed"]))
    train_dataloader, eval_dataloader = feature_dataloaders(accelerator, batch_size, drop_last=True)
    model = AutoModelForSequenceClassification.from_pretrained("bert-base-cased", return_dict=True)
    model = model.to(accelerator.device)
    optimizer = schedulefree.AdamWScheduleFree(model.parameters(), lr=config["lr"], warmup_steps=100)
    model, optimizer, train_dataloader, eval_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader, eval_dataloader
    )

    for epoch in range(int(config["num_epochs"])):
        model.train()
        # The optimizer has its own train and eval modes, to be switched along with the model's.
        optimizer.train()
        for step, batch in enumerate(train_dataloader):
            train_step(accelerator, model, optimizer, None, batch, step, gradient_accumulation_steps)
        optimizer.eval()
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
