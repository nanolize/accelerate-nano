# Copyright 2022 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
import os
import sys

from manim import *

sys.path.insert(0, os.path.dirname(__file__))  # only the manim CLI adds it itself
from memory_layout import block, caption, cells, columns, labeled, legend, pack_skeleton


class Stage1(Scene):
    def construct(self):
        cpu_cells, gpu_cells, model_cells = columns(), cells(1, UP), cells(6, RIGHT)
        cpu = labeled(cpu_cells, "CPU", [-2.5, -0.5, 0])
        self.add(cpu, labeled(gpu_cells, "GPU").align_to(cpu, DOWN).shift(LEFT))
        self.play(*[Create(group, run_time=1) for group in (*cpu_cells, gpu_cells)])

        step = caption(
            "First, an empty model skeleton is loaded\n"
            f"into <span fgcolor='{YELLOW}'>memory</span> without using much RAM."
        )
        self.play(Write(step, run_time=2.5), *map(Write, legend()))

        self.add(labeled(model_cells, "Model", [3, -1, 0]))
        pieces = [block(YELLOW, 0.7).move_to(cell) for cell in model_cells]
        for piece in pieces:
            piece.generate_target()
            # Each setter rescales both dimensions, so the targets end up square.
            piece.target.height = 0.46 / 4
            piece.target.width = 0.46 / 3
        pack_skeleton([piece.target for piece in pieces], cpu_cells[0][0])
        self.play(*[cell.animate(run_time=0.5).set_stroke(YELLOW) for cell in model_cells])
        self.play(*[MoveToTarget(piece, run_time=1.5) for piece in pieces])
        self.wait()
