# Copyright 2024 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
import os
import sys

from manim import *

sys.path.insert(0, os.path.dirname(__file__))  # only the manim CLI adds it itself
from loader_layout import stacked_notes


class Stage4(Scene):
    def construct(self):
        notes = stacked_notes(
            18,
            "To understand the next part fully, let's define two terms,\n"
            f"<span fgcolor='{RED}'>`batch_size`</span> and <span fgcolor='{BLUE}'>`global_batch_size`</span>:",
            f"\n\n● <span fgcolor='{RED}'>`batch_size`</span>: \n"
            "\tThis will be defined as the batch size seen on a given\n\t*individual* GPU",
            f"\n\n● <span fgcolor='{BLUE}'>`global_batch_size`</span>:\n"
            "\tThis will be defined as the *total* number of\n\tdifferent items seen in the dataset, across all GPUs",
            "\n\nSo if we have a dataset of 64 items, 8 GPUs, \n"
            "and a `batch_size` of 8, each *step* will go through\nthe entire dataset one time as 8*8=64",
        )
        for step, run_time in zip(notes, (4, 4, 4, 6)):
            self.play(Write(step, run_time=run_time))
        self.wait()
