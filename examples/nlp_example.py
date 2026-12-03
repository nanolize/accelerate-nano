# Copyright 2021 The HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.
# complete_nlp_example.py and the by_feature scripts import the helpers below.
import argparse
import os

import evaluate
import torch
from datasets import load_dataset
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup, set_seed

from accelerate import Accelerator, DistributedType


MAX_GPU_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 32
# Set by the test suite: by_feature scripts then train 2 epochs on the small MRPC sample under tests/.
MOCKED = os.environ.get("TESTING_MOCKED_DATALOADERS") == "1"


def get_dataloaders(
    accelerator: Accelerator,
    batch_size: int = 16,
    drop_last: bool = True,
    datasets=None,
    eval_splits=("validation",),
    tokenizer_name="bert-base-cased",
):
    """
    Returns the train loader followed by one loader per name in `eval_splits`. `datasets` defaults to GLUE MRPC;
    `drop_last` drops the last partial train batch, and the last eval batch too under fp8.
    """
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if datasets is None:
        datasets = load_dataset("nyu-mll/glue", "mrpc")

    def tokenize(examples):
        return tokenizer(examples["sentence1"], examples["sentence2"], truncation=True, max_length=None)

    with accelerator.main_process_first():
        tokenized = datasets.map(tokenize, batched=True, remove_columns=["idx", "sentence1", "sentence2"])
    tokenized = tokenized.rename_column("label", "labels")

    def collate(examples):
        precision = accelerator.mixed_precision
        return tokenizer.pad(
            examples,
            padding="longest",
            # fixed-length batches keep XLA from recompiling
            max_length=128 if accelerator.distributed_type == DistributedType.XLA else None,
            pad_to_multiple_of=16 if precision == "fp8" else None if precision == "no" else 8,
            return_tensors="pt",
        )

    train_dataloader = DataLoader(
        tokenized["train"], shuffle=True, collate_fn=collate, batch_size=batch_size, drop_last=drop_last
    )
    return train_dataloader, *(
        DataLoader(
            tokenized[split],
            shuffle=False,
            collate_fn=collate,
            batch_size=EVAL_BATCH_SIZE,
            drop_last=drop_last and accelerator.mixed_precision == "fp8",
        )
        for split in eval_splits
    )


def feature_dataloaders(accelerator, batch_size=16, drop_last=False):
    if MOCKED:
        from accelerate.test_utils.training import mocked_dataloaders

        return mocked_dataloaders(accelerator, batch_size)
    return get_dataloaders(accelerator, batch_size, drop_last)


def split_batch_size(accelerator, batch_size):
    """Caps the batch size at MAX_GPU_BATCH_SIZE (except on XLA); returns (batch_size, gradient_accumulation_steps)."""
    if batch_size > MAX_GPU_BATCH_SIZE and accelerator.distributed_type != DistributedType.XLA:
        return MAX_GPU_BATCH_SIZE, batch_size // MAX_GPU_BATCH_SIZE
    return batch_size, 1


def prepare_training(accelerator, config, train_dataloader, eval_dataloader, gradient_accumulation_steps=1):
    """Returns the prepared (model, optimizer, train_dataloader, eval_dataloader, lr_scheduler)."""
    model = AutoModelForSequenceClassification.from_pretrained("bert-base-cased", return_dict=True)
    # Must precede the optimizer creation on TPU.
    model = model.to(accelerator.device)
    optimizer = AdamW(params=model.parameters(), lr=config["lr"])
    lr_scheduler = get_linear_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=100,
        num_training_steps=len(train_dataloader) * int(config["num_epochs"]) // gradient_accumulation_steps,
    )
    return accelerator.prepare(model, optimizer, train_dataloader, eval_dataloader, lr_scheduler)


def train_step(accelerator, model, optimizer, lr_scheduler, batch, step, gradient_accumulation_steps=1):
    """Forward and backward pass, with an optimizer step every `gradient_accumulation_steps`; returns the loss."""
    batch.to(accelerator.device)
    loss = model(**batch).loss / gradient_accumulation_steps
    accelerator.backward(loss)
    if step % gradient_accumulation_steps == 0:
        optimizer.step()
        if lr_scheduler is not None:
            lr_scheduler.step()
        optimizer.zero_grad()
    return loss


def evaluate_epoch(accelerator, model, eval_dataloader, metric, epoch, show_predictions=False):
    model.eval()
    for batch in eval_dataloader:
        batch.to(accelerator.device)
        with torch.no_grad():
            outputs = model(**batch)
        predictions, references = accelerator.gather_for_metrics((outputs.logits.argmax(dim=-1), batch["labels"]))
        if show_predictions:
            print(f"=====  {predictions}")
        metric.add_batch(predictions=predictions, references=references)
    eval_metric = metric.compute()
    accelerator.print(f"epoch {epoch}:", eval_metric)
    return eval_metric


def training_function(config, args):
    accelerator = Accelerator(cpu=args.cpu, mixed_precision=args.mixed_precision)
    metric = evaluate.load("glue", "mrpc")
    batch_size, gradient_accumulation_steps = split_batch_size(accelerator, int(config["batch_size"]))

    set_seed(int(config["seed"]))
    train_dataloader, eval_dataloader = get_dataloaders(accelerator, batch_size)
    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = prepare_training(
        accelerator, config, train_dataloader, eval_dataloader, gradient_accumulation_steps
    )

    for epoch in range(int(config["num_epochs"])):
        model.train()
        for step, batch in enumerate(train_dataloader):
            train_step(accelerator, model, optimizer, lr_scheduler, batch, step, gradient_accumulation_steps)
        evaluate_epoch(accelerator, model, eval_dataloader, metric, epoch, show_predictions=True)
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
