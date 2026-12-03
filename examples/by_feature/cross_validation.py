# Copyright 2022 The HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.
import argparse
import sys
from pathlib import Path

import evaluate
import numpy as np
import torch
from datasets import DatasetDict, load_dataset
from sklearn.model_selection import StratifiedKFold
from transformers import set_seed

from accelerate import Accelerator


sys.path.append(str(Path(__file__).resolve().parents[1]))  # the shared helpers live in examples/nlp_example.py
from nlp_example import evaluate_epoch, get_dataloaders, prepare_training, split_batch_size, train_step  # noqa: E402


def get_fold_dataloaders(
    accelerator: Accelerator, dataset: DatasetDict, train_idxs: list[int], valid_idxs: list[int], batch_size: int = 16
):
    """Train and validation loaders over the given rows of the train split, a test loader over the validation split."""
    fold = DatasetDict(
        {
            "train": dataset["train"].select(train_idxs),
            "validation": dataset["train"].select(valid_idxs),
            "test": dataset["validation"],
        }
    )
    return get_dataloaders(accelerator, batch_size, drop_last=False, datasets=fold, eval_splits=("validation", "test"))


def training_function(config, args):
    datasets = load_dataset("nyu-mll/glue", "mrpc")
    kfold = StratifiedKFold(n_splits=int(args.num_folds))
    accelerator = Accelerator(cpu=args.cpu, mixed_precision=args.mixed_precision)
    metric = evaluate.load("glue", "mrpc")
    gradient_accumulation_steps = split_batch_size(accelerator, int(config["batch_size"]))[1]
    set_seed(int(config["seed"]))

    # Only the labels matter for a stratified split, so the features are a placeholder.
    folds = kfold.split(np.zeros(datasets["train"].num_rows), datasets["train"]["label"])
    test_predictions = []
    test_references = []
    for i, (train_idxs, valid_idxs) in enumerate(folds):
        train_dataloader, eval_dataloader, test_dataloader = get_fold_dataloaders(
            accelerator, datasets, train_idxs, valid_idxs
        )
        model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = prepare_training(
            accelerator, config, train_dataloader, eval_dataloader, gradient_accumulation_steps
        )

        for epoch in range(int(config["num_epochs"])):
            model.train()
            for step, batch in enumerate(train_dataloader):
                train_step(accelerator, model, optimizer, lr_scheduler, batch, step, gradient_accumulation_steps)
            evaluate_epoch(accelerator, model, eval_dataloader, metric, epoch)

        fold_predictions = []
        for batch in test_dataloader:
            batch.to(accelerator.device)
            with torch.no_grad():
                outputs = model(**batch)
            predictions, references = accelerator.gather_for_metrics((outputs.logits, batch["labels"]))
            fold_predictions.append(predictions.cpu())
            if i == 0:
                test_references.append(references.cpu())
        test_predictions.append(torch.cat(fold_predictions, dim=0))
        model, optimizer = accelerator.free_memory(model, optimizer)

    test_references = torch.cat(test_references, dim=0)
    preds = torch.stack(test_predictions, dim=0).sum(dim=0).div(int(args.num_folds)).argmax(dim=-1)
    test_metric = metric.compute(predictions=preds, references=test_references)
    accelerator.print("Average test metrics from all folds:", test_metric)
    accelerator.end_training()


def main():
    parser = argparse.ArgumentParser(description="Simple example of training script.")
    parser.add_argument(
        "--mixed_precision",
        choices=["no", "fp16", "bf16", "fp8"],
        help="Whether to use mixed precision. Choosebetween fp16 and bf16 (bfloat16). Bf16 requires PyTorch >= 1.10.and an Nvidia Ampere GPU.",
    )
    parser.add_argument("--cpu", action="store_true", help="If passed, will train on the CPU.")
    parser.add_argument("--num_folds", type=int, default=3, help="The number of splits to perform across the dataset")
    args = parser.parse_args()
    config = {"lr": 2e-5, "num_epochs": 3, "seed": 42, "batch_size": 16}
    training_function(config, args)


if __name__ == "__main__":
    main()
