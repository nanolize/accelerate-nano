import random
from typing import Optional, Union

import numpy as np
import torch

from ..state import AcceleratorState
from .constants import TORCH_DISTRIBUTED_OPERATION_TYPES
from .dataclasses import DistributedType, RNGType
from .imports import get_torch_accelerator_backend, is_torch_xla_available


if is_torch_xla_available():
    import torch_xla.core.xla_model as xm


def set_seed(seed: int, device_specific: bool = False, deterministic: bool = False):
    if device_specific:
        seed += AcceleratorState().process_index
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # check_available=False: seeding may happen before a notebook launcher forks, so no device may be initialized.
    device_type, device_module = get_torch_accelerator_backend(check_available=False)
    # torch.manual_seed covers MPS and backends registered with torch.accelerator.
    if device_type not in (None, "mps") and device_module is not torch.accelerator:
        device_module.manual_seed_all(seed)
    if is_torch_xla_available():
        xm.set_rng_state(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True)


def synchronize_rng_state(rng_type: Union[str, RNGType], generator: Optional[torch.Generator] = None):
    if isinstance(rng_type, RNGType):
        rng_type = rng_type.value
    device_module = None
    if rng_type == "torch":
        rng_state = torch.get_rng_state()
    elif rng_type == "xla":
        assert is_torch_xla_available(), "Can't synchronize XLA seeds as torch_xla is unavailable."
        rng_state = torch.tensor(xm.get_rng_state())
    elif rng_type == "generator":
        assert generator is not None, "Need a generator to synchronize its seed."
        rng_state = generator.get_state()
    else:
        device_type, device_module = get_torch_accelerator_backend()
        assert device_type == rng_type, f"Can't synchronize {rng_type.upper()} seeds without that device."
        if device_module is torch.accelerator:
            # torch.accelerator.random only exists from PyTorch 2.14 and has no set_rng_state yet.
            device_module = torch.get_device_module(device_type)
            if hasattr(torch.accelerator, "random"):
                rng_state = torch.accelerator.random.get_rng_state()
            else:
                rng_state = device_module.get_rng_state()
        else:
            rng_state = device_module.get_rng_state()

    state = AcceleratorState()
    if state.distributed_type == DistributedType.XLA:
        rng_state = rng_state.to(xm.xla_device())
        xm.collective_broadcast([rng_state])
        xm.mark_step()
        rng_state = rng_state.cpu()
    elif state.distributed_type == DistributedType.MULTI_CPU:
        torch.distributed.broadcast(rng_state, 0)
    elif state.distributed_type in TORCH_DISTRIBUTED_OPERATION_TYPES:
        rng_state = rng_state.to(state.device)
        torch.distributed.broadcast(rng_state, 0)
        rng_state = rng_state.cpu()

    if rng_type == "torch":
        torch.set_rng_state(rng_state)
    elif rng_type == "xla":
        xm.set_rng_state(rng_state.item())
    elif rng_type == "generator":
        generator.set_state(rng_state)
    else:
        device_module.set_rng_state(rng_state)


def synchronize_rng_states(rng_types: list[Union[str, RNGType]], generator: Optional[torch.Generator] = None):
    for rng_type in rng_types:
        synchronize_rng_state(rng_type, generator=generator)
