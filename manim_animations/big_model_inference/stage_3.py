# Copyright 2022 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
import os
import sys

from manim import *

sys.path.insert(0, os.path.dirname(__file__))  # only the manim CLI adds it itself
from memory_layout import caption, disk, loaded_checkpoint, opening_frame


class Stage3(Scene):
    def construct(self):
        frame = opening_frame(self)
        checkpoint, fills, slots = loaded_checkpoint(frame.cpu)
        loaded = [fill.copy().move_to(slot) for fill, slot in zip(fills, slots)]
        self.add(checkpoint, *fills, *loaded, frame.checkpoint_key)

        step = caption(
            "Based on the passed in configuration, weights are stored in\n"
            "a variety of np.memmaps on disk or to a particular device."
        )
        disk_cells, disk_text = disk()
        self.play(Write(step, run_time=3), Write(disk_text, run_time=1), Create(disk_cells, run_time=1))

        offloaded = [fill.copy() for fill in loaded]
        for fill, cell in zip(offloaded, disk_cells[0]):
            fill.generate_target().move_to(cell).scale(0.5)
        self.play(*[MoveToTarget(fill, run_time=1.5) for fill in offloaded])
        self.play(FadeOut(step))

        step = caption("Then, the checkpoint is removed from memory\nthrough garbage collection.")
        self.play(Write(step, run_time=3))
        self.play(FadeOut(*checkpoint, *fills, *loaded))
        self.wait()
