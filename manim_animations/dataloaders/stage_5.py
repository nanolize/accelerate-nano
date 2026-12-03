# Copyright 2024 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
import os
import sys

from manim import *

sys.path.insert(0, os.path.dirname(__file__))  # only the manim CLI adds it itself
from loader_layout import shard_demo, sharded_frame


class Stage5(Scene):
    def construct(self):
        rows, samplers, outputs = sharded_frame(
            self,
            "# We enable this by default\naccelerator = Accelerator()\ndataloader = DataLoader(...)\n"
            "dataloader = accelerator.prepare(dataloader)\nfor batch in dataloader:\n\t...",
        )
        self.play(*[Create(mobject, run_time=1) for mobject in (*outputs, rows, *samplers)])
        shard_demo(
            self,
            rows,
            samplers,
            outputs,
            "Since we splice the dataset between each GPU,\nthe models weights can be averaged during `backward()`\n"
            "Acting as though we did one giant epoch\nvery quickly.",
            [-2.5, -2, 0],
        )
