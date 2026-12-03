# Copyright 2022 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0; see the LICENSE file of the repository.

import functools
import gc
import inspect
from typing import Optional

from .imports import get_torch_accelerator_backend


def clear_device_cache(garbage_collection: bool = False) -> None:
    if garbage_collection:
        gc.collect()

    device_type, device_module = get_torch_accelerator_backend()
    # hpu reserves all device memory for the process and has no cache to empty
    if device_type not in (None, "hpu") and hasattr(device_module, "empty_cache"):
        device_module.empty_cache()


def release_memory(*objects) -> list:
    # Returns one `None` per object, for the caller to assign back to its variables.
    objects = [None] * len(objects)
    clear_device_cache(garbage_collection=True)
    return objects


def should_reduce_batch_size(exception: Exception) -> bool:
    statements = [
        " out of memory.",  # CUDA, HIP, XPU
        "MPS backend out of memory",
        "cuDNN error: CUDNN_STATUS_NOT_SUPPORTED.",
        "DefaultCPUAllocator: can't allocate memory",
        "FATAL ERROR :: MODULE:PT_DEVMEM Allocation failed",  # HPU
    ]
    if isinstance(exception, RuntimeError) and len(exception.args) == 1:
        return any(statement in exception.args[0] for statement in statements)
    return False


def find_executable_batch_size(
    function: Optional[callable] = None,
    starting_batch_size: int = 128,
    reduce_batch_size_fn: Optional[callable] = None,
):
    # Decorator: `function` gets the batch size as first argument and is retried with a smaller one
    # (`reduce_batch_size_fn()`, by default 0.9 times the last) after each out-of-memory error.
    if function is None:
        return functools.partial(
            find_executable_batch_size,
            starting_batch_size=starting_batch_size,
            reduce_batch_size_fn=reduce_batch_size_fn,
        )

    batch_size = starting_batch_size

    def wrapper(*args, **kwargs):
        nonlocal batch_size
        clear_device_cache(garbage_collection=True)
        params = list(inspect.signature(function).parameters)
        if len(params) < len(args) + 1:
            arg_str = ", ".join(f"{arg}={value}" for arg, value in zip(params[1:], args[1:]))
            raise TypeError(
                f"Batch size was passed into `{function.__name__}` as the first argument when called."
                f"Remove this as the decorator already does so: `{function.__name__}({arg_str})`"
            )
        while True:
            if batch_size == 0:
                raise RuntimeError("No executable batch size found, reached zero.")
            try:
                return function(batch_size, *args, **kwargs)
            except Exception as e:
                if not should_reduce_batch_size(e):
                    raise
                clear_device_cache(garbage_collection=True)
                batch_size = int(batch_size * 0.9) if reduce_batch_size_fn is None else reduce_batch_size_fn()

    return wrapper
