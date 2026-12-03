# Copyright 2022 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0; see the LICENSE file of the repository.

import warnings

from .state import AcceleratorState, GradientState


# The wrapper steps the scheduler itself, which torch reports as stepping it out of order.
warnings.filterwarnings("ignore", category=UserWarning, module="torch.optim.lr_scheduler")


class AcceleratedScheduler:
    # Steps `scheduler` only when the optimizers really stepped, and once per process when the batches are
    # not split between them, since each process then saw a batch of its own.
    def __init__(self, scheduler, optimizers, step_with_optimizer: bool = True, split_batches: bool = False):
        self.scheduler = scheduler
        self.optimizers = optimizers if isinstance(optimizers, (list, tuple)) else [optimizers]
        self.split_batches = split_batches
        self.step_with_optimizer = step_with_optimizer
        self.gradient_state = GradientState()

    def step(self, *args, **kwargs):
        if not self.step_with_optimizer:
            self.scheduler.step(*args, **kwargs)
            return

        if not self.gradient_state.sync_gradients:
            # an accumulation step still counts as a step for the scheduler's own bookkeeping
            if self.gradient_state.adjust_scheduler:
                self.scheduler._step_count += 1
            return

        if any(opt.step_was_skipped for opt in self.optimizers):
            return
        if self.split_batches:
            self.scheduler.step(*args, **kwargs)
            return
        for _ in range(AcceleratorState().num_processes):
            # OneCycleLR raises past `total_steps`, which happens when `drop_last` was not used
            if not hasattr(self.scheduler, "total_steps") or self.scheduler._step_count <= self.scheduler.total_steps:
                self.scheduler.step(*args, **kwargs)

    def get_last_lr(self):
        return self.scheduler.get_last_lr()

    def state_dict(self):
        return self.scheduler.state_dict()

    def load_state_dict(self, state_dict):
        self.scheduler.load_state_dict(state_dict)

    def get_lr(self):
        return self.scheduler.get_lr()

    def print_lr(self, *args, **kwargs):
        return self.scheduler.print_lr(*args, **kwargs)
