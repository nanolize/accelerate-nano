# Copyright 2022 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
import os
import sys

from manim import *

sys.path.insert(0, os.path.dirname(__file__))  # only the manim CLI adds it itself
from memory_layout import block, caption, disk, opening_frame


class Stage4(Scene):
    def construct(self):
        frame = opening_frame(self)
        disk_group = disk()
        weights = [block(BLUE, 0.8).move_to(cell).scale(0.5) for cell in disk_group[0][0]]
        self.add(disk_group, *weights, frame.checkpoint_key)

        step = caption("The offloaded weights are all sent to the CPU.")
        self.play(Write(step, run_time=3))
        for i, (weight, layer) in enumerate(zip(weights, frame.model)):
            in_model = weight.copy().scale(2.0)
            in_model.generate_target().move_to(layer)
            weight.generate_target().move_to(frame.cpu[0][i]).scale(2.0)
            if i == 0:
                self.remove(*frame.skeleton)
            self.play(MoveToTarget(weight), MoveToTarget(in_model), layer.animate.set_stroke(WHITE))
        self.play(FadeOut(step))

        step = caption(
            "Finally, hooks are added to each weight in the model\n"
            "to transfer the weights from CPU to GPU\n"
            "\t\tand back when needed."
        )
        self.play(Write(step, run_time=3))
        self.play(
            *[
                Write(Arrow(start=UP, end=DOWN, color=RED, buff=0.5).next_to(layer.get_left(), UP, buff=0.2))
                for layer in frame.model
            ]
        )
        self.wait()
