# Copyright 2021 The HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.
# Checkpoint folders are named `epoch_{i}` or `step_{i}`.
import os


def parse_checkpointing_steps(value):
    """Returns "epoch", the step interval as an int, or None when the option was not passed."""
    if value is None or value == "epoch":
        return value
    if value.isdigit():
        return int(value)
    raise ValueError(f"Argument `checkpointing_steps` must be either a number or `epoch`. `{value}` passed.")


def checkpoint_name(checkpoint):
    return os.path.splitext(os.path.basename(checkpoint))[0]


def resume(accelerator, checkpoint, steps_per_epoch):
    """Loads the state; returns (starting_epoch, resume_step), where resume_step is None for an epoch checkpoint."""
    accelerator.print(f"Resumed from checkpoint: {checkpoint}")
    accelerator.load_state(checkpoint)
    name = checkpoint_name(checkpoint)
    if "epoch" in name:
        return int(name.replace("epoch_", "")) + 1, None
    return divmod(int(name.replace("step_", "")), steps_per_epoch)


def save_checkpoint(accelerator, output_dir, name):
    accelerator.save_state(name if output_dir is None else os.path.join(output_dir, name))
