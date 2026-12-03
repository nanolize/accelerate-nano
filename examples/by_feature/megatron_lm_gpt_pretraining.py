# Copyright 2021 The HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.
import json
import math
import os
import sys

import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, get_scheduler
from transformers.utils import check_min_version, send_example_telemetry

from accelerate import Accelerator, DistributedType, init_empty_weights
from accelerate.utils import MegatronLMDummyScheduler


sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # the shared helpers live beside this file
from deepspeed_with_config_support import (
    add_hub_and_checkpoint_args,
    build_dataloaders,
    check_args,
    choose_block_size,
    grouped_parameters,
    init_trackers,
    load_config_and_tokenizer,
    load_model,
    load_raw_datasets,
    log_training_start,
    logger,
    new_parser,
    setup,
)  # noqa: E402


check_min_version("4.23.0.dev0")


def parse_args():
    parser = new_parser()
    parser.add_argument(
        "--overwrite_cache", action="store_true", help="Overwrite the cached training and evaluation sets"
    )
    add_hub_and_checkpoint_args(parser)
    parser.add_argument(
        "--initial_megatron_lm_checkpoint", help="If the training should start from a Megatron-LM checkpoint."
    )
    parser.add_argument(
        "--with_tracking", action="store_true", help="Whether to enable experiment trackers for logging."
    )
    parser.add_argument(
        "--report_to",
        default="all",
        help='The integration to report the results and logs to. Supported platforms are `"tensorboard"`, `"wandb"`, `"comet_ml"`, and `"dvclive"`, and `"swanlab"`. Use `"all"` (default) to report to all integrations.Only applicable when `--with_tracking` is passed.',
    )
    return check_args(parser.parse_args())


def load_initial_megatron_checkpoint(args, accelerator):
    """Loads a checkpoint converted with the Megatron bridge, which must look like iteration 0 of a Megatron-LM run."""
    assert accelerator.distributed_type == DistributedType.MEGATRON_LM, (
        "initial_megatron_lm_checkpoint should only be used with Megatron-LM"
    )
    assert args.resume_from_checkpoint is None, (
        "resume_from_checkpoint should not be provided when initial_megatron_lm_checkpoint is provided"
    )
    checkpoint_dir = args.initial_megatron_lm_checkpoint
    accelerator.print(
        f"Loading Megatron-LM checkpoint from the initial checkpoint (directly from the release directory converted using megatron bridge): {checkpoint_dir}"
    )
    latest_iter_file = os.path.join(checkpoint_dir, "latest_checkpointed_iteration.txt")
    assert os.path.isfile(latest_iter_file), f"{latest_iter_file} does not exist in {checkpoint_dir}"
    with open(latest_iter_file) as f:
        contents = f.read().strip()
    assert contents == "0", (
        f"latest_checkpointed_iteration.txt in {checkpoint_dir} must contain only '0' (found '{contents}'), please mannually change it to '0' and rename the directory release to iter_0000000, also make sure megatron_lm_no_load_optim is set to true in the config file"
    )
    iter0_dir = os.path.join(checkpoint_dir, "iter_0000000")
    assert os.path.isdir(iter0_dir), (
        f"{iter0_dir} directory does not exist in {checkpoint_dir}, please rename the release directory to iter_0000000"
    )
    accelerator.load_state(checkpoint_dir)


def save_model(args, accelerator, model):
    accelerator.wait_for_everyone()
    accelerator.unwrap_model(model).save_pretrained(
        args.output_dir, is_main_process=accelerator.is_main_process, save_function=accelerator.save
    )


def main():
    args = parse_args()
    send_example_telemetry("run_clm_no_trainer", args)

    tracking = {"log_with": args.report_to, "project_dir": args.output_dir} if args.with_tracking else {}
    accelerator = Accelerator(gradient_accumulation_steps=args.gradient_accumulation_steps, **tracking)
    api, repo_id = setup(args, accelerator)
    megatron = accelerator.distributed_type == DistributedType.MEGATRON_LM

    raw_datasets = load_raw_datasets(args)
    config, tokenizer = load_config_and_tokenizer(args)
    if args.model_name_or_path and (
        args.resume_from_checkpoint is not None or args.initial_megatron_lm_checkpoint is not None
    ):
        # The weights come from the checkpoint, so none are loaded here.
        assert config is not None, "config should not be None for Megatron-LM"
        with init_empty_weights():
            model = AutoModelForCausalLM.from_config(config)
    else:
        model = load_model(args, config)
    model.resize_token_embeddings(len(tokenizer))

    train_dataset, train_dataloader, eval_dataloader = build_dataloaders(
        args, accelerator, raw_datasets, tokenizer, choose_block_size(args, tokenizer)
    )

    optimizer = torch.optim.AdamW(
        grouped_parameters(model, args.weight_decay, ["bias", "layer_norm.weight"]), lr=args.learning_rate
    )

    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    overrode_max_train_steps = args.max_train_steps is None
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch

    if megatron:
        # Megatron-LM builds its own scheduler from these numbers.
        lr_scheduler = MegatronLMDummyScheduler(
            optimizer=optimizer,
            total_num_steps=args.max_train_steps,
            warmup_num_steps=args.num_warmup_steps,
        )
    else:
        lr_scheduler = get_scheduler(
            name=args.lr_scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=args.num_warmup_steps * args.gradient_accumulation_steps,
            num_training_steps=args.max_train_steps * args.gradient_accumulation_steps,
        )

    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, eval_dataloader, lr_scheduler
    )

    if accelerator.distributed_type == DistributedType.XLA:
        model.tie_weights()

    # The dataloader may have been sharded, which changes the number of steps.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    checkpointing_steps = args.checkpointing_steps
    if checkpointing_steps is not None and checkpointing_steps.isdigit():
        checkpointing_steps = int(checkpointing_steps)

    if args.with_tracking:
        init_trackers(args, accelerator)

    if megatron:
        total_batch_size = accelerator.state.megatron_lm_plugin.global_batch_size
    else:
        total_batch_size = (
            args.per_device_train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
        )
    log_training_start(args, train_dataset, total_batch_size, args.gradient_accumulation_steps)
    progress_bar = tqdm(range(args.max_train_steps), disable=not accelerator.is_local_main_process)
    starting_epoch = 0
    resume_step = None

    if args.resume_from_checkpoint:
        accelerator.print(f"Resumed from checkpoint: {args.resume_from_checkpoint}")
        accelerator.load_state(args.resume_from_checkpoint)
        name = os.path.splitext(os.path.basename(args.resume_from_checkpoint))[0]
        if "epoch" in name:
            starting_epoch = int(name.replace("epoch_", "")) + 1
        else:
            # `step_{i}` counts optimizer updates, the dataloader counts batches.
            starting_epoch, resume_step = divmod(
                int(name.replace("step_", "")) * args.gradient_accumulation_steps, len(train_dataloader)
            )

    if args.initial_megatron_lm_checkpoint:
        load_initial_megatron_checkpoint(args, accelerator)

    progress_bar.update(starting_epoch * num_update_steps_per_epoch)
    completed_steps = starting_epoch * num_update_steps_per_epoch

    for epoch in range(starting_epoch, args.num_train_epochs):
        model.train()
        total_loss = 0
        for step, batch in enumerate(train_dataloader):
            if epoch == starting_epoch and resume_step is not None and step < resume_step:
                if step % args.gradient_accumulation_steps == 0:
                    progress_bar.update(1)
                    completed_steps += 1
                continue

            with accelerator.accumulate(model):
                loss = model(**batch).loss
                if args.with_tracking:
                    total_loss += loss.detach().float()
                accelerator.backward(loss)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                progress_bar.update(1)
                completed_steps += 1

            if isinstance(checkpointing_steps, int) and completed_steps % checkpointing_steps == 0:
                output_dir = f"step_{completed_steps}"
                if args.output_dir is not None:
                    output_dir = os.path.join(args.output_dir, output_dir)
                accelerator.save_state(output_dir)
            if completed_steps >= args.max_train_steps:
                break

        model.eval()
        losses = []
        for batch in eval_dataloader:
            with torch.no_grad():
                loss = model(**batch).loss
            # Megatron-LM already returns the loss averaged over all processes.
            if megatron:
                losses.append(loss)
            else:
                losses.append(accelerator.gather_for_metrics(loss.repeat(args.per_device_eval_batch_size)))
        try:
            eval_loss = torch.mean(torch.tensor(losses) if megatron else torch.cat(losses))
            perplexity = math.exp(eval_loss)
        except OverflowError:
            perplexity = float("inf")

        logger.info(f"epoch {epoch}: perplexity: {perplexity} eval_loss: {eval_loss}")

        if args.with_tracking:
            accelerator.log(
                {
                    "perplexity": perplexity,
                    "eval_loss": eval_loss,
                    "train_loss": total_loss.item() / len(train_dataloader),
                    "epoch": epoch,
                    "step": completed_steps,
                },
                step=completed_steps,
            )

        if args.push_to_hub and epoch < args.num_train_epochs - 1:
            save_model(args, accelerator, model)
            if accelerator.is_main_process:
                tokenizer.save_pretrained(args.output_dir)
                api.upload_folder(
                    repo_id=repo_id,
                    folder_path=args.output_dir,
                    commit_message=f"Training in progress epoch {epoch}",
                    run_as_future=True,
                )

        if args.checkpointing_steps == "epoch":
            output_dir = f"epoch_{epoch}"
            if args.output_dir is not None:
                output_dir = os.path.join(args.output_dir, output_dir)
            accelerator.save_state(output_dir)

    if args.output_dir is not None:
        if megatron:
            accelerator.wait_for_everyone()
            accelerator.save_state(args.output_dir)
        else:
            save_model(args, accelerator, model)
        if accelerator.is_main_process:
            tokenizer.save_pretrained(args.output_dir)
            if args.push_to_hub:
                api.upload_folder(
                    repo_id=repo_id,
                    folder_path=args.output_dir,
                    commit_message="End of training",
                )

        with open(os.path.join(args.output_dir, "all_results.json"), "w") as f:
            json.dump({"perplexity": perplexity}, f)

    accelerator.end_training()


if __name__ == "__main__":
    main()
