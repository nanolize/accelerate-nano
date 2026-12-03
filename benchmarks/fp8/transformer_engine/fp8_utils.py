import sys
from pathlib import Path

import torch
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import DelayedScaling, Format

from accelerate import Accelerator
from accelerate.utils import TERecipeKwargs, set_seed
from accelerate.utils.transformer_engine import convert_model


sys.path.append(str(Path(__file__).resolve().parent.parent))

from fp8_common import *  # noqa: E402, F403
from fp8_common import MODEL_NAME, get_named_parameters, get_training_utilities, train_and_evaluate  # noqa: E402


FP8_RECIPE = {"amax_history_len": 32, "amax_compute_algo": "max"}


def recipe_handlers():
    return [TERecipeKwargs(fp8_format="HYBRID", **FP8_RECIPE)]


def convert_to_te(model, optimizer):
    "Swaps in Transformer Engine layers, points `optimizer` at their parameters and returns the baseline FP8 recipe."
    old = get_named_parameters(model)
    with torch.no_grad():
        convert_model(model)
    new = get_named_parameters(model)
    replacements = {param: new[name] for name, param in old.items()}
    for group in optimizer.param_groups:
        group["params"] = [replacements[param] for param in group["params"]]
    return DelayedScaling(fp8_format=Format.HYBRID, **FP8_RECIPE)


def fp8_forward(model, batch, fp8_recipe):
    with te.fp8_autocast(enabled=True, fp8_recipe=fp8_recipe):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return model(**batch)


def train_distributed_baseline(wrap):
    "`wrap(model, accelerator)` returns the distributed version of the converted model."
    set_seed(42)
    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = get_training_utilities(MODEL_NAME)
    accelerator = Accelerator()
    device = accelerator.device
    model.to(device)
    fp8_recipe = convert_to_te(model, optimizer)
    model = wrap(model, accelerator)

    def step(batch):
        fp8_forward(model, batch.to(device), fp8_recipe).loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        lr_scheduler.step()

    return train_and_evaluate(model, train_dataloader, eval_dataloader, step, accelerator, epochs=2)
