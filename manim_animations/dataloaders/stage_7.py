# Copyright 2024 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
import os
import sys

from manim import *

sys.path.insert(0, os.path.dirname(__file__))  # only the manim CLI adds it itself
from loader_layout import highlight, note, pack, sharded_frame, tiles_over


class Stage7(Scene):
    def construct(self):
        rows, samplers, outputs = sharded_frame(
            self,
            "accelerator = Accelerator(dispatch_batches=True)\ndataloader = DataLoader(...)\n"
            "dataloader = accelerator.prepare(dataloader)\nfor batch in dataloader:\n\t...",
            (1.02, 1.02),
            (1.02, 0.98),
        )
        step = note(
            "When using a `DataLoaderDispatcher`, all\nof the samples are collected from GPU 0's dataset,\n"
            "then divided and sent to each GPU.\nAs a result, this will be slower.",
            [-2.5, -2, 0],
        )
        self.play(Write(step, run_time=3.5))

        # The first sampler collects the whole dataset, each row as two half-height lines of four.
        tiles = tiles_over(rows, 0.115)
        corner = samplers[0].get_corner(DOWN + LEFT)
        collect = [
            move
            for i, row in enumerate(tiles)
            for move in pack(row, corner, RIGHT + UP, 0.0125, (0.25 * i, 0.125 + 0.25 * i))
        ]
        self.play(*highlight(rows))
        self.play(*collect)
        self.play(
            *[
                move
                for i, row in enumerate(tiles)
                for move in pack(row, outputs[3 - i].get_corner(UP + LEFT), RIGHT + DOWN, 0.01, (-0.25, 0), 0.23)
            ]
        )
        self.wait()
