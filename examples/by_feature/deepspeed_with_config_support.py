# Copyright 2022 The HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.
# megatron_lm_gpt_pretraining.py imports the helpers defined before `evaluate`.
import argparse
import json
import logging
import math
import os
import random
from itertools import chain
from pathlib import Path

import datasets
import torch
import transformers
from datasets import load_dataset
from huggingface_hub import HfApi
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import (
    CONFIG_MAPPING,
    MODEL_MAPPING,
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    SchedulerType,
    default_data_collator,
    get_scheduler,
)
from transformers.utils.versions import require_version

from accelerate import Accelerator, DistributedType
from accelerate.logging import get_logger
from accelerate.utils import DummyOptim, DummyScheduler, set_seed


# Both scripts log under the name they have when run directly.
logger = get_logger("__main__")

require_version("datasets>=1.8.0", "To fix: pip install -r examples/pytorch/language-modeling/requirements.txt")

MODEL_CONFIG_CLASSES = list(MODEL_MAPPING.keys())
MODEL_TYPES = tuple(conf.model_type for conf in MODEL_CONFIG_CLASSES)


def new_parser():
    parser = argparse.ArgumentParser(description="Finetune a transformers model on a causal language modeling task")
    parser.add_argument("--dataset_name", help="The name of the dataset to use (via the datasets library).")
    parser.add_argument(
        "--dataset_config_name", help="The configuration name of the dataset to use (via the datasets library)."
    )
    parser.add_argument("--train_file", help="A csv or a json file containing the training data.")
    parser.add_argument("--validation_file", help="A csv or a json file containing the validation data.")
    parser.add_argument(
        "--validation_split_percentage",
        default=5,
        help="The percentage of the train set used as validation set in case there's no validation split",
    )
    parser.add_argument(
        "--model_name_or_path", help="Path to pretrained model or model identifier from huggingface.co/models."
    )
    parser.add_argument("--config_name", help="Pretrained config name or path if not the same as model_name")
    parser.add_argument("--tokenizer_name", help="Pretrained tokenizer name or path if not the same as model_name")
    parser.add_argument(
        "--use_slow_tokenizer",
        action="store_true",
        help="If passed, will use a slow tokenizer (not backed by the 🤗 Tokenizers library).",
    )
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=8,
        help="Batch size (per device) for the training dataloader.",
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=8,
        help="Batch size (per device) for the evaluation dataloader.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-5,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument("--weight_decay", type=float, default=0.0, help="Weight decay to use.")
    parser.add_argument("--num_train_epochs", type=int, default=3, help="Total number of training epochs to perform.")
    parser.add_argument(
        "--max_train_steps",
        type=int,
        help="Total number of training steps to perform. If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--lr_scheduler_type",
        type=SchedulerType,
        default="linear",
        help="The scheduler type to use.",
        choices=["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"],
    )
    parser.add_argument(
        "--num_warmup_steps", type=int, default=0, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument("--output_dir", help="Where to store the final model.")
    parser.add_argument("--seed", type=int, help="A seed for reproducible training.")
    parser.add_argument("--model_type", help="Model type to use if training from scratch.", choices=MODEL_TYPES)
    parser.add_argument(
        "--block_size",
        type=int,
        help="Optional input sequence length after tokenization. The training dataset will be truncated in block of this size for training. Default to the model max input length for single sentence inputs (take into account special tokens).",
    )
    parser.add_argument(
        "--preprocessing_num_workers", type=int, help="The number of processes to use for the preprocessing."
    )
    return parser


def add_hub_and_checkpoint_args(parser):
    parser.add_argument(
        "--no_keep_linebreaks", action="store_true", help="Do not keep line breaks when using TXT files."
    )
    parser.add_argument("--push_to_hub", action="store_true", help="Whether or not to push the model to the Hub.")
    parser.add_argument(
        "--hub_model_id", help="The name of the repository to keep in sync with the local `output_dir`."
    )
    parser.add_argument("--hub_token", help="The token to use to push to the Model Hub.")
    parser.add_argument(
        "--checkpointing_steps",
        help="Whether the various states should be saved at the end of every n steps, or 'epoch' for each epoch.",
    )
    parser.add_argument("--resume_from_checkpoint", help="If the training should continue from a checkpoint folder.")


def check_args(args):
    if args.dataset_name is None and args.train_file is None and args.validation_file is None:
        raise ValueError("Need either a dataset name or a training/validation file.")
    for name in ("train_file", "validation_file"):
        file = getattr(args, name)
        if file is not None:
            assert file.split(".")[-1] in ["csv", "json", "txt"], f"`{name}` should be a csv, json or txt file."
    if args.push_to_hub:
        assert args.output_dir is not None, "Need an `output_dir` to create a repo when `--push_to_hub` is passed."
    return args


def parse_args():
    parser = new_parser()
    parser.add_argument(
        "--overwrite_cache", type=bool, default=False, help="Overwrite the cached training and evaluation sets"
    )
    add_hub_and_checkpoint_args(parser)
    parser.add_argument(
        "--load_best_model", action="store_true", help="Whether to load the best model at the end of training"
    )
    parser.add_argument(
        "--with_tracking", action="store_true", help="Whether to enable experiment trackers for logging."
    )
    parser.add_argument(
        "--report_to",
        default="all",
        help='The integration to report the results and logs to. Supported platforms are `"tensorboard"`, `"wandb"`, `"comet_ml"`, `"dvclive"`, and `"swanlab"`. Use `"all"` (default) to report to all integrations.Only applicable when `--with_tracking` is passed.',
    )
    return check_args(parser.parse_args())


def setup(args, accelerator):
    """Sets up logging, the seed and the output folder or Hub repo; returns (api, repo_id), None unless pushing."""
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()

    if args.seed is not None:
        set_seed(args.seed)

    api = repo_id = None
    if accelerator.is_main_process:
        if args.push_to_hub:
            api = HfApi(token=args.hub_token)
            repo_name = args.hub_model_id or Path(args.output_dir).absolute().name
            repo_id = api.create_repo(repo_name, exist_ok=True).repo_id
            with open(os.path.join(args.output_dir, ".gitignore"), "w") as gitignore:
                gitignore.write("step_*\nepoch_*\n")
        elif args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)
    accelerator.wait_for_everyone()
    return api, repo_id


def load_raw_datasets(args):
    """A `validation` split missing from the source is cut from the first --validation_split_percentage of `train`."""
    if args.dataset_name is not None:
        source, kwargs = (args.dataset_name, args.dataset_config_name), {}
    else:
        data_files = {}
        if args.train_file is not None:
            data_files["train"] = args.train_file
        if args.validation_file is not None:
            data_files["validation"] = args.validation_file
        extension = args.train_file.split(".")[-1]
        kwargs = {"data_files": data_files}
        if extension == "txt":
            extension = "text"
            kwargs["keep_linebreaks"] = not args.no_keep_linebreaks
        source = (extension,)
    raw_datasets = load_dataset(*source, **kwargs)
    if "validation" not in raw_datasets.keys():
        percentage = args.validation_split_percentage
        raw_datasets["validation"] = load_dataset(*source, split=f"train[:{percentage}%]", **kwargs)
        raw_datasets["train"] = load_dataset(*source, split=f"train[{percentage}%:]", **kwargs)
    return raw_datasets


def load_config_and_tokenizer(args):
    if args.config_name:
        config = AutoConfig.from_pretrained(args.config_name)
    elif args.model_name_or_path:
        config = AutoConfig.from_pretrained(args.model_name_or_path)
    else:
        config = CONFIG_MAPPING[args.model_type]()
        logger.warning("You are instantiating a new config instance from scratch.")

    tokenizer_name = args.tokenizer_name or args.model_name_or_path
    if not tokenizer_name:
        raise ValueError(
            "You are instantiating a new tokenizer from scratch. This is not supported by this script."
            "You can do it from another script, save it, and load it from here, using --tokenizer_name."
        )
    return config, AutoTokenizer.from_pretrained(tokenizer_name, use_fast=not args.use_slow_tokenizer)


def load_model(args, config):
    if args.model_name_or_path:
        return AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path,
            from_tf=bool(".ckpt" in args.model_name_or_path),
            config=config,
        )
    logger.info("Training new model from scratch")
    return AutoModelForCausalLM.from_config(config)


def choose_block_size(args, tokenizer):
    """--block_size or, without it, the model max length; never above the model max length nor, by default, 1024."""
    max_length = tokenizer.model_max_length
    if args.block_size is None:
        if max_length > 1024:
            logger.warning(
                f"The tokenizer picked seems to have a very large `model_max_length` ({max_length}). "
                "Picking 1024 instead. You can change that default value by passing --block_size xxx."
            )
        return min(max_length, 1024)
    if args.block_size > max_length:
        logger.warning(
            f"The block_size passed ({args.block_size}) is larger than the maximum length for the model"
            f"({max_length}). Using block_size={max_length}."
        )
    return min(args.block_size, max_length)


def build_dataloaders(args, accelerator, raw_datasets, tokenizer, block_size):
    """Tokenizes and regroups the texts into blocks; returns (train_dataset, train_dataloader, eval_dataloader)."""
    column_names = raw_datasets["train"].column_names
    text_column_name = "text" if "text" in column_names else column_names[0]

    def tokenize_function(examples):
        return tokenizer(examples[text_column_name])

    def group_texts(examples):
        joined = {k: list(chain(*examples[k])) for k in examples.keys()}
        total_length = len(joined[list(examples.keys())[0]])
        # Drop the remainder, unless the batch holds less than one block.
        if total_length >= block_size:
            total_length = (total_length // block_size) * block_size
        result = {k: [t[i : i + block_size] for i in range(0, total_length, block_size)] for k, t in joined.items()}
        result["labels"] = result["input_ids"].copy()
        return result

    with accelerator.main_process_first():
        tokenized_datasets = raw_datasets.map(
            tokenize_function,
            batched=True,
            num_proc=args.preprocessing_num_workers,
            remove_columns=column_names,
            load_from_cache_file=not args.overwrite_cache,
            desc="Running tokenizer on dataset",
        )
    with accelerator.main_process_first():
        lm_datasets = tokenized_datasets.map(
            group_texts,
            batched=True,
            num_proc=args.preprocessing_num_workers,
            load_from_cache_file=not args.overwrite_cache,
            desc=f"Grouping texts in chunks of {block_size}",
        )

    train_dataset = lm_datasets["train"]
    for index in random.sample(range(len(train_dataset)), 3):
        logger.info(f"Sample {index} of the training set: {train_dataset[index]}.")

    train_dataloader = DataLoader(
        train_dataset, shuffle=True, collate_fn=default_data_collator, batch_size=args.per_device_train_batch_size
    )
    eval_dataloader = DataLoader(
        lm_datasets["validation"], collate_fn=default_data_collator, batch_size=args.per_device_eval_batch_size
    )
    return train_dataset, train_dataloader, eval_dataloader


def grouped_parameters(model, weight_decay, no_decay):
    """Two optimizer groups: parameters whose name contains one of `no_decay` get no weight decay."""
    decay, rest = [], []
    for name, param in model.named_parameters():
        (rest if any(nd in name for nd in no_decay) else decay).append(param)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": rest, "weight_decay": 0.0}]


def log_training_start(args, train_dataset, total_batch_size, gradient_accumulation_steps):
    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.per_device_train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")


def init_trackers(args, accelerator):
    experiment_config = vars(args)
    # Trackers cannot log an enum.
    experiment_config["lr_scheduler_type"] = experiment_config["lr_scheduler_type"].value
    accelerator.init_trackers("clm_no_trainer", experiment_config)


def evaluate(args, model, eval_dataloader, accelerator):
    """Returns (perplexity, eval_loss)."""
    model.eval()
    losses = []
    for batch in eval_dataloader:
        with torch.no_grad():
            outputs = model(**batch)
        losses.append(accelerator.gather_for_metrics(outputs.loss.repeat(args.per_device_eval_batch_size)))
    eval_loss = torch.mean(torch.cat(losses))
    try:
        perplexity = math.exp(eval_loss)
    except OverflowError:
        perplexity = float("inf")
    return perplexity, eval_loss


def main():
    args = parse_args()

    tracking = {"log_with": args.report_to, "project_dir": args.output_dir} if args.with_tracking else {}
    accelerator = Accelerator(gradient_accumulation_steps=args.gradient_accumulation_steps, **tracking)
    api, repo_id = setup(args, accelerator)

    raw_datasets = load_raw_datasets(args)
    config, tokenizer = load_config_and_tokenizer(args)
    model = load_model(args, config)
    model.resize_token_embeddings(len(tokenizer))

    block_size = choose_block_size(args, tokenizer)
    if args.block_size is None:
        block_size = 1024
    train_dataset, train_dataloader, eval_dataloader = build_dataloaders(
        args, accelerator, raw_datasets, tokenizer, block_size
    )

    # A DeepSpeed config file that defines the optimizer or scheduler takes over: placeholders stand in for them.
    deepspeed_plugin = accelerator.state.deepspeed_plugin
    optimizer_cls = (
        torch.optim.AdamW
        if deepspeed_plugin is None or "optimizer" not in deepspeed_plugin.deepspeed_config
        else DummyOptim
    )
    optimizer = optimizer_cls(
        grouped_parameters(model, args.weight_decay, ["bias", "LayerNorm.weight"]), lr=args.learning_rate
    )

    if accelerator.distributed_type == DistributedType.XLA:
        model.tie_weights()

    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / accelerator.gradient_accumulation_steps)
    overrode_max_train_steps = args.max_train_steps is None
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    else:
        args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    if deepspeed_plugin is None or "scheduler" not in deepspeed_plugin.deepspeed_config:
        lr_scheduler = get_scheduler(
            name=args.lr_scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=args.num_warmup_steps,
            num_training_steps=args.max_train_steps,
        )
    else:
        lr_scheduler = DummyScheduler(
            optimizer, total_num_steps=args.max_train_steps, warmup_num_steps=args.num_warmup_steps
        )

    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, eval_dataloader, lr_scheduler
    )

    # The dataloader may have been sharded, which changes the number of steps.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / accelerator.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    checkpointing_steps = args.checkpointing_steps
    if checkpointing_steps is not None and checkpointing_steps.isdigit():
        checkpointing_steps = int(checkpointing_steps)

    if args.with_tracking:
        init_trackers(args, accelerator)

    log_training_start(
        args,
        train_dataset,
        args.per_device_train_batch_size * accelerator.num_processes * accelerator.gradient_accumulation_steps,
        accelerator.gradient_accumulation_steps,
    )
    progress_bar = tqdm(range(args.max_train_steps), disable=not accelerator.is_local_main_process)
    completed_steps = 0
    starting_epoch = 0
    resume_step = None
    best_metric = None
    best_metric_checkpoint = None

    if args.resume_from_checkpoint:
        accelerator.load_state(args.resume_from_checkpoint)
        accelerator.print(f"Resumed from checkpoint: {args.resume_from_checkpoint}")
        name = os.path.splitext(os.path.basename(args.resume_from_checkpoint))[0]
        if "epoch" in name:
            starting_epoch = int(name.replace("epoch_", "")) + 1
            completed_steps = starting_epoch * num_update_steps_per_epoch
        else:
            starting_epoch, resume_step = divmod(int(name.replace("step_", "")), num_update_steps_per_epoch)
            completed_steps = resume_step

    progress_bar.update(completed_steps)

    for epoch in range(starting_epoch, args.num_train_epochs):
        model.train()
        total_loss = 0
        active_dataloader = train_dataloader
        if epoch == starting_epoch and resume_step is not None:
            active_dataloader = accelerator.skip_first_batches(train_dataloader, resume_step)
        for batch in active_dataloader:
            with accelerator.accumulate(model):
                loss = model(**batch).loss
                accelerator.backward(loss)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

                if accelerator.sync_gradients:
                    progress_bar.update(1)
                    completed_steps += 1

            if args.with_tracking:
                total_loss += accelerator.reduce(loss.detach().clone()).item()

            if isinstance(checkpointing_steps, int) and completed_steps % checkpointing_steps == 0:
                output_dir = f"step_{completed_steps}"
                if args.output_dir is not None:
                    output_dir = os.path.join(args.output_dir, output_dir)
                accelerator.save_state(output_dir)

            if completed_steps >= args.max_train_steps:
                break

        perplexity, eval_loss = evaluate(args, model, eval_dataloader, accelerator)
        logger.info(f"epoch {epoch}: perplexity: {perplexity} eval_loss: {eval_loss}")

        if args.with_tracking:
            accelerator.log(
                {
                    "perplexity": perplexity,
                    "eval_loss": eval_loss,
                    "train_loss": total_loss / len(train_dataloader),
                    "epoch": epoch,
                    "step": completed_steps,
                },
                step=completed_steps,
            )

        if checkpointing_steps == "epoch":
            accelerator.save_state(os.path.join(args.output_dir, f"epoch_{epoch}"))

        if best_metric is None or best_metric > perplexity:
            best_metric = perplexity
            best_metric_checkpoint = os.path.join(args.output_dir, "best_checkpoint")
            accelerator.save_state(best_metric_checkpoint)
            accelerator.print(f"New best metric: {best_metric} at epoch {epoch}")
            accelerator.print(f"best_metric_checkpoint: {best_metric_checkpoint}")

    if args.load_best_model:
        accelerator.load_state(best_metric_checkpoint)

    perplexity, eval_loss = evaluate(args, model, eval_dataloader, accelerator)
    logger.info(f"Best model metrics: perplexity: {perplexity} eval_loss: {eval_loss}")
    if perplexity != best_metric:
        raise AssertionError(
            f"Best metric {best_metric} does not match the metric {perplexity} of the loaded best model."
        )

    if args.output_dir is not None:
        accelerator.wait_for_everyone()
        accelerator.unwrap_model(model).save_pretrained(
            args.output_dir,
            is_main_process=accelerator.is_main_process,
            save_function=accelerator.save,
            # DeepSpeed ZeRO-3 shards the weights, so they are collected through the accelerator.
            state_dict=accelerator.get_state_dict(model),
        )
        if accelerator.is_main_process:
            tokenizer.save_pretrained(args.output_dir)
            if args.push_to_hub:
                api.upload_folder(
                    repo_id=repo_id,
                    folder_path=args.output_dir,
                    commit_message="End of training",
                )

        with open(os.path.join(args.output_dir, "all_results.json"), "w") as f:
            json.dump({"perplexity": perplexity, "eval_loss": eval_loss.item()}, f)

    accelerator.end_training()


if __name__ == "__main__":
    main()
