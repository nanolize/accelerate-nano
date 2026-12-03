# Copyright 2022 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0; see the LICENSE file of the repository.

from __future__ import annotations

import functools
import logging
import os

from .state import PartialState


def get_verbosity() -> int:
    return logging.getLogger("accelerate").getEffectiveLevel()


def set_verbosity(verbosity: int | str) -> None:
    # Sets the level of the "accelerate" logger only; loggers with a level of their own keep it.
    if isinstance(verbosity, str):
        verbosity = verbosity.upper()
    logging.getLogger("accelerate").setLevel(verbosity)


def set_verbosity_debug() -> None:
    set_verbosity(logging.DEBUG)


def set_verbosity_info() -> None:
    set_verbosity(logging.INFO)


def set_verbosity_warning() -> None:
    set_verbosity(logging.WARNING)


def set_verbosity_error() -> None:
    set_verbosity(logging.ERROR)


class MultiProcessAdapter(logging.LoggerAdapter):
    # The logging methods take two more keyword arguments: `main_process_only` (default True) and
    # `in_order` (default False), which logs on every process, one after the other.
    @staticmethod
    def _should_log(main_process_only):
        return not main_process_only or PartialState().is_main_process

    def process(self, msg, kwargs):
        msg, kwargs = super().process(msg, kwargs)
        # so that the caller reported in the record is not this adapter
        kwargs.setdefault("stacklevel", 2)
        return f"[RANK {PartialState().process_index}] {msg}", kwargs

    def log(self, level, msg, *args, **kwargs):
        if PartialState._shared_state == {}:
            raise RuntimeError(
                "You must initialize the accelerate state by calling either `PartialState()` or `Accelerator()` before using the logging utility."
            )
        main_process_only = kwargs.pop("main_process_only", True)
        in_order = kwargs.pop("in_order", False)

        if not self.isEnabledFor(level):
            return
        msg, kwargs = self.process(msg, kwargs)
        if in_order:
            state = PartialState()
            for i in range(state.num_processes):
                if i == state.process_index:
                    self.logger.log(level, msg, *args, **kwargs)
                state.wait_for_everyone()
        elif self._should_log(main_process_only):
            self.logger.log(level, msg, *args, **kwargs)

    # The cache key is the arguments, so one message is emitted once whoever the caller is.
    @functools.lru_cache(None)
    def warning_once(self, *args, **kwargs):
        self.warning(*args, **kwargs)


def get_logger(name: str, log_level: str | None = None):
    # `log_level` defaults to ACCELERATE_LOG_LEVEL and, when one of them is given, is also set on the root logger.
    if log_level is None:
        log_level = os.environ.get("ACCELERATE_LOG_LEVEL", None)
    logger = logging.getLogger(name)
    if log_level is not None:
        logger.setLevel(log_level.upper())
        logger.root.setLevel(log_level.upper())
    return MultiProcessAdapter(logger, {})
