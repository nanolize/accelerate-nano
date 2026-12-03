# Copyright 2021 The HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.
import argparse
import gc
import sys
import threading
from pathlib import Path

import evaluate
import psutil
import torch
from torch.distributed.fsdp.fully_sharded_data_parallel import FullOptimStateDictConfig, FullStateDictConfig
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup, set_seed

from accelerate import Accelerator, FullyShardedDataParallelPlugin, PartialState


sys.path.append(str(Path(__file__).resolve().parents[1]))  # the shared helpers live in examples/
from checkpoint_utils import checkpoint_name, parse_checkpointing_steps, save_checkpoint  # noqa: E402
from nlp_example import MOCKED, evaluate_epoch, get_dataloaders, split_batch_size  # noqa: E402


def b2mb(x):
    return int(x / 2**20)


class TorchTracemalloc:
    """
    Measures the memory of the block it wraps. `begin`, `end` and `peak` are device bytes; `used`, `peaked`,
    `cpu_used` and `cpu_peaked` are MiB relative to the start, the CPU ones from the process RSS.
    """

    @property
    def device_module(self):
        module = getattr(torch, PartialState().device.type, None)
        return module if hasattr(module, "memory_allocated") else None

    def __enter__(self):
        gc.collect()
        self.begin = self.end = self.peak = 0
        module = self.device_module
        if module is not None:
            module.empty_cache()
            module.reset_max_memory_allocated()
            self.begin = module.memory_allocated()
        self.process = psutil.Process()
        self.cpu_begin = self.cpu_mem_used()
        self.peak_monitoring = True
        threading.Thread(target=self.peak_monitor_func, daemon=True).start()
        return self

    def cpu_mem_used(self):
        return self.process.memory_info().rss

    def peak_monitor_func(self):
        # Busy-polls on purpose: a sleep could miss a short-lived peak.
        self.cpu_peak = -1
        while True:
            self.cpu_peak = max(self.cpu_mem_used(), self.cpu_peak)
            if not self.peak_monitoring:
                break

    def __exit__(self, *exc):
        self.peak_monitoring = False
        gc.collect()
        module = self.device_module
        if module is not None:
            module.empty_cache()
            self.end = module.memory_allocated()
            self.peak = module.max_memory_allocated()
        self.used = b2mb(self.end - self.begin)
        self.peaked = b2mb(self.peak - self.begin)
        self.cpu_end = self.cpu_mem_used()
        self.cpu_used = b2mb(self.cpu_end - self.cpu_begin)
        self.cpu_peaked = b2mb(self.cpu_peak - self.cpu_begin)


def report_memory(accelerator, tracemalloc, phase, epoch, tracking):
    total_peak = tracemalloc.peaked + b2mb(tracemalloc.begin)
    accelerator.print(f"Memory before entering the {phase} : {b2mb(tracemalloc.begin)}")
    accelerator.print(f"Memory consumed at the end of the {phase} (end-begin): {tracemalloc.used}")
    accelerator.print(f"Peak Memory consumed during the {phase} (max-begin): {tracemalloc.peaked}")
    accelerator.print(f"Total Peak Memory consumed during the {phase} (max): {total_peak}")
    if tracking:
        accelerator.log({f"{phase}_total_peak_memory": total_peak}, step=epoch)


def training_function(config, args):
    if MOCKED:
        config["num_epochs"] = 2
    fsdp_plugin = FullyShardedDataParallelPlugin(
        state_dict_config=FullStateDictConfig(offload_to_cpu=False, rank0_only=False),
        optim_state_dict_config=FullOptimStateDictConfig(offload_to_cpu=False, rank0_only=False),
    )
    # --cpu and --mixed_precision only apply together with --with_tracking.
    if args.with_tracking:
        accelerator = Accelerator(
            cpu=args.cpu,
            mixed_precision=args.mixed_precision,
            log_with="wandb",
            project_dir=args.logging_dir,
            fsdp_plugin=fsdp_plugin,
        )
    else:
        accelerator = Accelerator(fsdp_plugin=fsdp_plugin)
    accelerator.print(accelerator.distributed_type)

    checkpointing_steps = parse_checkpointing_steps(args.checkpointing_steps)
    num_epochs = int(config["num_epochs"])

    if args.with_tracking:
        accelerator.init_trackers("fsdp_glue_no_trainer", vars(args))

    metric = evaluate.load("glue", "mrpc")
    batch_size, gradient_accumulation_steps = split_batch_size(accelerator, int(config["batch_size"]))
    train_dataloader, eval_dataloader = get_dataloaders(
        accelerator, batch_size, drop_last=False, tokenizer_name=args.model_name_or_path
    )

    set_seed(int(config["seed"]))
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name_or_path, return_dict=True, low_cpu_mem_usage=True
    )

    no_decay = ["bias", "LayerNorm.weight"]
    decay_params, other_params = [], []
    for name, param in model.named_parameters():
        (other_params if any(nd in name for nd in no_decay) else decay_params).append(param)
    optimizer = torch.optim.AdamW(
        params=[
            {"params": decay_params, "weight_decay": 0.003},
            {"params": other_params, "weight_decay": 0.0},
        ],
        lr=config["lr"],
        weight_decay=2e-4,
    )
    lr_scheduler = get_linear_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=10,
        num_training_steps=(len(train_dataloader) * num_epochs) // gradient_accumulation_steps,
    )

    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, eval_dataloader, lr_scheduler
    )

    overall_step = 0
    if args.resume_from_checkpoint:
        accelerator.print(f"Resumed from checkpoint: {args.resume_from_checkpoint}")
        accelerator.load_state(args.resume_from_checkpoint)
        # Only the epochs that are left get trained.
        name = checkpoint_name(args.resume_from_checkpoint)
        if "epoch" in name:
            num_epochs -= int(name.replace("epoch_", ""))
        else:
            num_epochs -= int(name.replace("step_", "")) // len(train_dataloader)

    for epoch in range(num_epochs):
        with TorchTracemalloc() as tracemalloc:
            model.train()
            total_loss = 0
            for step, batch in enumerate(train_dataloader):
                batch.to(accelerator.device)
                loss = model(**batch).loss
                if args.with_tracking:
                    total_loss += loss.detach().float()
                accelerator.backward(loss)
                if step % gradient_accumulation_steps == 0:
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()

                overall_step += 1
                if isinstance(checkpointing_steps, int) and overall_step % checkpointing_steps == 0:
                    save_checkpoint(accelerator, args.output_dir, f"step_{overall_step}")
        report_memory(accelerator, tracemalloc, "train", epoch, args.with_tracking)

        with TorchTracemalloc() as tracemalloc:
            eval_metric = evaluate_epoch(accelerator, model, eval_dataloader, metric, epoch)
            if args.with_tracking:
                accelerator.log(
                    {
                        "accuracy": eval_metric["accuracy"],
                        "f1": eval_metric["f1"],
                        "train_loss": total_loss.item() / len(train_dataloader),
                    },
                    step=epoch,
                )
            if checkpointing_steps == "epoch":
                save_checkpoint(accelerator, args.output_dir, f"epoch_{epoch}")
        report_memory(accelerator, tracemalloc, "eval", epoch, args.with_tracking)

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
    parser.add_argument("--resume_from_checkpoint", help="If the training should continue from a checkpoint folder.")
    parser.add_argument(
        "--with_tracking",
        action="store_true",
        help="Whether to load in all available experiment trackers from the environment and use them for logging.",
    )
    parser.add_argument(
        "--output_dir",
        default=".",
        help="Optional save directory where all checkpoint folders will be stored. Default is the current working directory.",
    )
    parser.add_argument("--logging_dir", default="logs", help="Location on where to store experiment tracking logs`")
    parser.add_argument(
        "--model_name_or_path",
        help="Path to pretrained model or model identifier from huggingface.co/models.",
        required=True,
    )
    args = parser.parse_args()
    config = {"lr": 2e-5, "num_epochs": 3, "seed": 42, "batch_size": 16}
    training_function(config, args)


if __name__ == "__main__":
    main()
