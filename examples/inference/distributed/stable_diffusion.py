# Copyright 2024 The HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.
import torch
from diffusers import DiffusionPipeline

from accelerate import PartialState


pipe = DiffusionPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=torch.float16)
distributed_state = PartialState()
pipe.to(distributed_state.device)

# With two processes the second one gets ["a chicken", "a chicken"]: its last image is a duplicate to drop.
with distributed_state.split_between_processes(["a dog", "a cat", "a chicken"], apply_padding=True) as prompt:
    result = pipe(prompt).images
