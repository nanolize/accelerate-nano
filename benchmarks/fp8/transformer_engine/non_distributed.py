"""
Checks that `accelerate` trains as well as raw Transformer Engine with FP8 on a single GPU.
"""

from fp8_utils import (
    MODEL_NAME,
    assert_same_results,
    convert_to_te,
    fp8_forward,
    get_training_utilities,
    recipe_handlers,
    train_and_evaluate,
)

from accelerate import Accelerator
from accelerate.state import AcceleratorState
from accelerate.utils import set_seed


def train_baseline():
    set_seed(42)
    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = get_training_utilities(MODEL_NAME)
    fp8_recipe = convert_to_te(model, optimizer)
    model.to("cuda")

    def step(batch):
        fp8_forward(model, batch.to("cuda"), fp8_recipe).loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        lr_scheduler.step()

    return train_and_evaluate(model, train_dataloader, eval_dataloader, step)


def train_integration():
    AcceleratorState._reset_state(True)
    accelerator = Accelerator(mixed_precision="fp8", kwargs_handlers=recipe_handlers())
    set_seed(42)
    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = get_training_utilities(
        MODEL_NAME, accelerator=accelerator
    )
    model, optimizer, lr_scheduler = accelerator.prepare(model, optimizer, lr_scheduler)

    def step(batch):
        accelerator.backward(model(**batch).loss)
        optimizer.step()
        optimizer.zero_grad()
        lr_scheduler.step()

    return train_and_evaluate(model, train_dataloader, eval_dataloader, step)


if __name__ == "__main__":
    assert_same_results(train_baseline(), train_integration())
