import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from safetensors.torch import load_model
from torch.amp import GradScaler

from .logging import get_logger
from .state import PartialState
from .utils import (
    MODEL_NAME,
    OPTIMIZER_NAME,
    RNG_STATE_NAME,
    SAFE_MODEL_NAME,
    SAMPLER_NAME,
    SCALER_NAME,
    SCHEDULER_NAME,
    get_pretty_name,
    get_torch_accelerator_backend,
    is_torch_xla_available,
    load,
    save,
)


if is_torch_xla_available():
    import torch_xla.core.xla_model as xm

logger = get_logger(__name__)


def _numbered(directory, stem, index, suffix=".bin"):
    """The file of the `index`-th object of a kind: `stem.bin`, `stem_1.bin`, ..."""
    return directory / f"{stem}{f'_{index}' if index > 0 else ''}{suffix}"


def _has_seedable_sampler(dataloader):
    from .data_loader import IterableDatasetShard, SeedableRandomSampler

    return isinstance(dataloader.dataset, IterableDatasetShard) and isinstance(
        dataloader.get_sampler(), SeedableRandomSampler
    )


def save_accelerator_state(
    output_dir: str,
    model_states: list[dict],
    optimizers: list,
    schedulers: list,
    dataloaders: list,
    process_index: int,
    step: int,
    scaler: Optional[GradScaler] = None,
    save_on_each_node: bool = False,
    safe_serialization: bool = True,
) -> Path:
    output_dir = Path(output_dir)
    for i, state in enumerate(model_states):
        if safe_serialization:
            file = _numbered(output_dir, SAFE_MODEL_NAME, i, ".safetensors")
        else:
            file = _numbered(output_dir, MODEL_NAME, i)
        save(state, file, save_on_each_node=save_on_each_node, safe_serialization=safe_serialization)
        logger.info(f"Model weights saved in {file}")

    for label, stem, objects in (("Optimizer", OPTIMIZER_NAME, optimizers), ("Scheduler", SCHEDULER_NAME, schedulers)):
        for i, obj in enumerate(objects):
            file = _numbered(output_dir, stem, i)
            save(obj.state_dict(), file, save_on_each_node=save_on_each_node, safe_serialization=False)
            logger.info(f"{label} state saved in {file}")

    for i, dataloader in enumerate(dataloaders):
        file = _numbered(output_dir, SAMPLER_NAME, i)
        if _has_seedable_sampler(dataloader):
            save(dataloader.get_sampler(), file, save_on_each_node=save_on_each_node, safe_serialization=False)
        if getattr(dataloader, "use_stateful_dataloader", False):
            torch.save(dataloader.state_dict(), _numbered(output_dir, "dl_state_dict", i))
        logger.info(f"Sampler state for dataloader {i} saved in {file}")

    if scaler is not None:
        file = output_dir / SCALER_NAME
        torch.save(scaler.state_dict(), file)
        logger.info(f"Gradient scaler state saved in {file}")

    states = {
        "step": step,
        "random_state": random.getstate(),
        "numpy_random_seed": np.random.get_state(),
        "torch_manual_seed": torch.get_rng_state(),
    }
    device_type, device_module = get_torch_accelerator_backend()
    if device_type is not None:
        if device_module is torch.accelerator:
            # torch.accelerator.random only exists from PyTorch 2.14.
            if hasattr(torch.accelerator, "random"):
                rng_state = torch.accelerator.random.get_rng_state()
            else:
                rng_state = torch.get_device_module(device_type).get_rng_state()
        elif device_type == "mps":
            rng_state = device_module.get_rng_state()
        else:
            rng_state = device_module.get_rng_state_all()
        states[f"torch_{device_type}_manual_seed"] = rng_state
    if is_torch_xla_available():
        states["xm_seed"] = xm.get_rng_state()
    file = output_dir / f"{RNG_STATE_NAME}_{process_index}.pkl"
    torch.save(states, file)
    logger.info(f"Random states saved in {file}")
    return output_dir


def load_accelerator_state(
    input_dir: str,
    models: list,
    optimizers: list,
    schedulers: list,
    dataloaders: list,
    process_index: int,
    scaler: Optional[GradScaler] = None,
    map_location=None,
    load_kwargs: Optional[dict] = None,
    **load_model_func_kwargs,
) -> dict:
    """Returns the `Accelerator` attributes to restore (`step`); the random states are restored on a best effort."""
    if map_location not in [None, "cpu", "on_device"]:
        raise TypeError(
            "Unsupported optimizer map location passed, please choose one of `None`, `'cpu'`, or `'on_device'`"
        )
    if map_location is None:
        map_location = "cpu"
    elif map_location == "on_device":
        map_location = PartialState().device
    if load_kwargs is None:
        load_kwargs = {}
    input_dir = Path(input_dir)

    for i, model in enumerate(models):
        file = _numbered(input_dir, SAFE_MODEL_NAME, i, ".safetensors")
        if file.exists():
            load_model(model, file, device=str(map_location), **load_model_func_kwargs)
        else:
            state_dict = load(_numbered(input_dir, MODEL_NAME, i), map_location=map_location)
            model.load_state_dict(state_dict, **load_model_func_kwargs)
    logger.info("All model weights loaded successfully")

    for i, optimizer in enumerate(optimizers):
        file = _numbered(input_dir, OPTIMIZER_NAME, i)
        optimizer.load_state_dict(load(file, map_location=map_location, **load_kwargs))
    logger.info("All optimizer states loaded successfully")

    for i, scheduler in enumerate(schedulers):
        scheduler.load_state_dict(load(_numbered(input_dir, SCHEDULER_NAME, i), **load_kwargs))
    logger.info("All scheduler states loaded successfully")

    for i, dataloader in enumerate(dataloaders):
        if _has_seedable_sampler(dataloader):
            dataloader.set_sampler(load(_numbered(input_dir, SAMPLER_NAME, i)))
        if getattr(dataloader, "use_stateful_dataloader", False):
            file = _numbered(input_dir, "dl_state_dict", i)
            if file.exists():
                dataloader.load_state_dict(load(file, **load_kwargs))
    logger.info("All dataloader sampler states loaded successfully")

    if scaler is not None:
        scaler.load_state_dict(load(input_dir / SCALER_NAME))
        logger.info("GradScaler state loaded successfully")

    override_attributes = {}
    try:
        states = load(input_dir / f"{RNG_STATE_NAME}_{process_index}.pkl")
        if "step" in states:
            override_attributes["step"] = states["step"]
        random.setstate(states["random_state"])
        np.random.set_state(states["numpy_random_seed"])
        torch.set_rng_state(states["torch_manual_seed"])
        device_type, device_module = get_torch_accelerator_backend()
        rng_key = f"torch_{device_type}_manual_seed"
        if device_type is not None and rng_key in states:
            if device_module is torch.accelerator:
                # torch.accelerator.random has no set_rng_state.
                torch.get_device_module(device_type).set_rng_state(states[rng_key])
            elif device_type == "mps":
                device_module.set_rng_state(states[rng_key])
            else:
                device_module.set_rng_state_all(states[rng_key])
        if is_torch_xla_available():
            xm.set_rng_state(states["xm_seed"])
        logger.info("All random states loaded successfully")
    except Exception:
        logger.info("Could not load random states")
    return override_attributes


def save_custom_state(obj, path: str, index: int = 0, save_on_each_node: bool = False) -> None:
    save_location = Path(path) / f"custom_checkpoint_{index}.pkl"
    logger.info(f"Saving the state of {get_pretty_name(obj)} to {save_location}")
    save(obj.state_dict(), save_location, save_on_each_node=save_on_each_node)


def load_custom_state(obj, path: str, index: int = 0) -> None:
    load_location = f"{path}/custom_checkpoint_{index}.pkl"
    logger.info(f"Loading the state of {get_pretty_name(obj)} from {load_location}")
    obj.load_state_dict(load(load_location, map_location="cpu", weights_only=False))
