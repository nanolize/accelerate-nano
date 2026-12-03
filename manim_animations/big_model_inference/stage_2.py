# Copyright 2022 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
import os
import sys

from manim import *

sys.path.insert(0, os.path.dirname(__file__))  # only the manim CLI adds it itself
from memory_layout import caption, loaded_checkpoint, opening_frame


class Stage2(Scene):
    def construct(self):
        frame = opening_frame(self)
        checkpoint, fills, slots = loaded_checkpoint(frame.cpu, buff=0.4)
        step = caption(
            f'Next, a <i><span fgcolor="{BLUE}">second</span></i> model is loaded into memory,\n'
            f'with the weights of a <span fgcolor="{BLUE}">single shard</span>.'
        )
        self.play(Write(step), Write(frame.checkpoint_key))
        self.play(Write(checkpoint[1], run_time=1), Create(checkpoint[0], run_time=1))

        loaded = [fill.copy() for fill in fills]
        for fill, slot in zip(loaded, slots):
            fill.generate_target().move_to(slot)
        self.play(*[GrowFromCenter(fill, run_time=1) for fill in fills])
        self.play(*[MoveToTarget(fill, run_time=1.5) for fill in loaded])
        self.wait()
