# Copyright 2024 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
import os
import sys

from manim import *

sys.path.insert(0, os.path.dirname(__file__))  # only the manim CLI adds it itself
from loader_layout import shard_demo, sharded_frame


class Stage6(Scene):
    def construct(self):
        frame = sharded_frame(
            self,
            "# We enable this by default\naccelerator = Accelerator()\ndataloader = DataLoader(..., shuffle=True)\n"
            "dataloader = accelerator.prepare(dataloader)\nfor batch in dataloader:\n\t...",
        )
        shard_demo(
            self,
            *frame,
            "During shuffling, each mini-batch's\noutput order will be modified",
            [-1.5, -2, 0],
            shuffle=True,
        )
