# Copyright 2024 The HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.
import argparse
import contextlib
import math
import os

import torch
from datasets import load_dataset
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_constant_schedule, set_seed

from accelerate import Accelerator, DistributedType


EVAL_BATCH_SIZE = 32
# Set by the test suite, to train 2 epochs on the small sample under tests/.
MOCKED = os.environ.get("TESTING_MOCKED_DATALOADERS") == "1"


def get_dataloaders(accelerator: Accelerator, batch_size: int = 16, max_training_samples=500):
    tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM-360M")
    tokenizer.pad_token = tokenizer.eos_token
    with accelerator.local_main_process_first():
        datasets = load_dataset("Salesforce/wikitext", "wikitext-2-v1")
        datasets["train"] = datasets["train"].select(range(max_training_samples))

    def tokenize(examples):
        return tokenizer(examples["text"], truncation=True, max_length=None, return_attention_mask=False)

    with accelerator.main_process_first():
        datasets = datasets.filter(lambda x: len(x) > 0, input_columns="text")
        tokenized = datasets.map(tokenize, batched=True, remove_columns=["text"])
        tokenized = tokenized.filter(lambda x: len(x) > 0, input_columns="input_ids")

    def collate(examples):
        precision = accelerator.mixed_precision
        batch = tokenizer.pad(
            examples,
            padding="max_length",
            max_length=(
                128
                if accelerator.distributed_type == DistributedType.XLA
                else max(len(e["input_ids"]) for e in examples)
            ),
            pad_to_multiple_of=16 if precision == "fp8" else None if precision == "no" else 8,
            return_tensors="pt",
        )
        # -100 keeps the padding out of the loss.
        batch["labels"] = torch.where(batch["input_ids"] == tokenizer.pad_token_id, -100, batch["input_ids"])
        return batch

    return (
        DataLoader(tokenized["train"], shuffle=False, collate_fn=collate, batch_size=batch_size),
        DataLoader(tokenized["validation"], shuffle=False, collate_fn=collate, batch_size=EVAL_BATCH_SIZE),
    )


if MOCKED:
    from accelerate.test_utils.training import mocked_dataloaders_for_autoregressive_models as get_dataloaders  # noqa: F811


def training_function(config, args):
    if MOCKED:
        config["num_epochs"] = 2
    gradient_accumulation_steps = int(args.gradient_accumulation_steps)
    accelerator = Accelerator(
        cpu=args.cpu,
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=gradient_accumulation_steps,
        **({"log_with": "wandb"} if args.with_wandb_tracking else {}),
    )
    if accelerator.distributed_type == DistributedType.XLA and gradient_accumulation_steps > 1:
        raise NotImplementedError(
            "Gradient accumulation on TPUs is currently not supported. Pass `gradient_accumulation_steps=1`"
        )
    num_epochs = int(config["num_epochs"])
    batch_size = int(config["batch_size"])
    num_processes = accelerator.num_processes

    if args.with_wandb_tracking:
        accelerator.init_trackers(
            os.path.split(__file__)[-1].split(".")[0],
            config,
            init_kwargs={"wandb": {"name": f"{num_processes}GPU-grad{gradient_accumulation_steps}-bs{batch_size}"}},
        )

    set_seed(int(config["seed"]))
    train_dataloader, eval_dataloader = get_dataloaders(accelerator, batch_size)
    model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM-360M")
    model = model.to(accelerator.device)
    optimizer = AdamW(params=model.parameters(), lr=config["lr"])
    lr_scheduler = get_constant_schedule(optimizer=optimizer)

    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, eval_dataloader, lr_scheduler
    )

    # The last update of an epoch accumulates whatever batches are left.
    total_gradient_updates = math.ceil(len(train_dataloader) / gradient_accumulation_steps)
    remainder = len(train_dataloader) % gradient_accumulation_steps or gradient_accumulation_steps

    for epoch in range(num_epochs):
        model.train()
        training_iterator = iter(train_dataloader)
        for update_step in range(total_gradient_updates):
            last_update = update_step == total_gradient_updates - 1
            batch_samples = [
                next(training_iterator) for _ in range(remainder if last_update else gradient_accumulation_steps)
            ]
            # The loss is normalized by the label tokens of the whole update, across batches and processes.
            local_num_items_in_batch = sum(batch["labels"][..., 1:].ne(-100).sum() for batch in batch_samples)
            num_items_in_batch = accelerator.gather(local_num_items_in_batch).sum().item()

            losses = []
            for i, batch in enumerate(batch_samples):
                # Gradients are only synchronized between processes on the last batch of the update.
                ctx = model.no_sync if i < len(batch_samples) - 1 and num_processes > 1 else contextlib.nullcontext
                with ctx():
                    outputs = model(**batch, use_cache=False, num_items_in_batch=num_items_in_batch)
                    # `backward` divides by the accumulation steps and gradients are averaged over processes.
                    loss = outputs.loss * gradient_accumulation_steps * num_processes
                    accelerator.backward(loss)
                    losses.append(loss.detach())

            grad_norm = accelerator.clip_grad_norm_(model.parameters(), config["max_grad_norm"])
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()

            losses = accelerator.gather(sum(losses)).sum().item() / (num_processes * gradient_accumulation_steps)
            grad_norm = grad_norm.detach().item() if isinstance(grad_norm, torch.Tensor) else grad_norm
            accelerator.print(
                f"epoch {epoch} - update step {update_step}:: grad norm: {grad_norm} ::train loss: {losses}"
            )
            if args.with_wandb_tracking:
                accelerator.log(
                    {
                        "train/grad_norm": grad_norm,
                        "train/epoch": epoch,
                        "train/loss": losses,
                    },
                    step=update_step + total_gradient_updates * epoch,
                )

        model.eval()
        losses = []
        for batch in eval_dataloader:
            with torch.no_grad():
                eval_loss = model(**batch, use_cache=False).loss
            # Collects the last (scaled) training loss, not `eval_loss`.
            losses.append(accelerator.gather_for_metrics(loss.repeat(EVAL_BATCH_SIZE)))

        losses = torch.cat(losses)
        try:
            eval_loss = torch.mean(losses)
            perplexity = math.exp(eval_loss)
        except OverflowError:
            perplexity = float("inf")

        accelerator.print(f"epoch {epoch}:: eval perplexity: {perplexity} eval_loss: {eval_loss}")
        if args.with_wandb_tracking:
            accelerator.log(
                {
                    "eval/perplexity": perplexity,
                    "eval/loss": eval_loss,
                    "eval/epoch": epoch,
                },
                step=update_step + total_gradient_updates * epoch,
            )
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
    parser.add_argument("--per_device_batch_size", type=int, default=2, help="The size of each minibatch")
    parser.add_argument("--cpu", action="store_true", help="If passed, will train on the CPU.")
    parser.add_argument(
        "--with_wandb_tracking",
        action="store_true",
        help="Whether to load in wandb from the environment and use them for logging.",
    )
    args = parser.parse_args()
    config = {"lr": 2e-5, "num_epochs": 3, "seed": 42, "batch_size": args.per_device_batch_size, "max_grad_norm": 1.0}
    training_function(config, args)


if __name__ == "__main__":
    main()
