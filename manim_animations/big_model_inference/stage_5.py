# Copyright 2022 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
import os
import sys

from manim import *

sys.path.insert(0, os.path.dirname(__file__))  # only the manim CLI adds it itself
from memory_layout import block, caption, disk, opening_frame


def outlines(*mobjects, **style):
    return [Circumscribe(mobject, fade_in=True, fade_out=True, buff=0.02, **style) for mobject in mobjects]


class Stage5(Scene):
    def construct(self):
        frame = opening_frame(self, skeleton=False)
        ram, gpu = frame.cpu[0], frame.gpu[0]
        layers = [block(BLUE, 0.8).move_to(cell) for cell in frame.model]
        weights = [block(BLUE, 0.8).move_to(cell) for cell in ram]
        self.add(*layers, *weights, disk(), frame.checkpoint_key)

        step = caption(
            "Now watch as an input is passed through the model\nand how the memory is utilized and handled."
        )
        self.play(Write(step))
        sample = Square(0.3).set_fill(RED, opacity=1.0).set_stroke(width=0.0).next_to(frame.model[0], LEFT, buff=0.5)
        self.play(Write(sample))
        sample.generate_target().next_to(layers[0], direction=LEFT, buff=0.02)
        self.play(MoveToTarget(sample))
        self.play(FadeOut(step))

        arrow = Arrow(start=UP, end=DOWN, color=RED, buff=0.5).next_to(layers[0].get_left(), UP, buff=0.2)
        weights[0].generate_target().move_to(gpu)
        step = caption(
            "As the input reaches a layer, the hook triggers\n"
            "and weights are moved from the CPU\n"
            "to the GPU and back."
        )
        self.play(Write(step, run_time=3))
        self.play(Write(arrow), *outlines(layers[0], weights[0], gpu, color=ORANGE, run_time=1))
        self.play(MoveToTarget(weights[0]))

        for i, layer in enumerate(layers):
            next_arrow = arrow.copy().next_to(layer.get_right() + 0.02, UP, buff=0.2)
            sample.generate_target().move_to(layer.get_right() + 0.02)
            self.play(
                AnimationGroup(
                    FadeOut(arrow, run_time=0.5),
                    MoveToTarget(sample, run_time=0.5),
                    FadeIn(next_arrow, run_time=0.5),
                    lag_ratio=0.2,
                )
            )
            arrow = next_arrow

            weights[i].generate_target().move_to(ram[i])
            if i < 5:
                run_time = 0.7 if i else 1
                weights[i + 1].generate_target().move_to(gpu)
                self.play(
                    *outlines(layer, ram[i], run_time=run_time),
                    *outlines(ram[i + 1], gpu, layers[i + 1], color=ORANGE, run_time=run_time),
                )
                self.play(*[MoveToTarget(weight, run_time=run_time) for weight in weights[i : i + 2]])
            else:
                self.play(*outlines(layer, ram[i], gpu, color=ORANGE, run_time=0.7))
                self.play(MoveToTarget(weights[i]))

        sample.generate_target().next_to(frame.model[-1], RIGHT + 0.02, buff=0.5)
        self.play(FadeOut(step), FadeOut(arrow, run_time=0.5))
        step = caption("Inference on a model too large for GPU memory\nis successfully completed.")
        self.play(Write(step, run_time=3), MoveToTarget(sample))
        self.wait()
