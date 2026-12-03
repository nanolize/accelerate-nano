# Copyright 2024 The HuggingFace Team. Licensed under the Apache License, Version 2.0.
from accelerate import Accelerator


accelerator = Accelerator()

accelerator.print(f"Accelerator state from the current environment:\n{accelerator.state}")
if accelerator.te_recipe_handler is not None:
    accelerator.print(f"FP8 config:\n{accelerator.te_recipe_handler}")
accelerator.end_training()
