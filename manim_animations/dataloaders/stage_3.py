# Copyright 2024 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
import os
import sys

from manim import *

sys.path.insert(0, os.path.dirname(__file__))  # only the manim CLI adds it itself
from loader_layout import stacked_notes


class Stage3(Scene):
    def construct(self):
        self.add(
            *stacked_notes(
                24,
                "To combat this, Accelerate employs one of two different\n"
                "Sampler wrapper methods depending on the scenario:",
                "1. Sharding the dataset before drawing:\n"
                f"\t● <span fgcolor='{RED}'>IterableDatasetShard</span>\n"
                f"\t● <span fgcolor='{RED}'>BatchSamplerShard</span>",
                "\n\n2. Splitting the batch after drawing:\n"
                f"\t● <span fgcolor='{BLUE}'>DataLoaderDispatcher</span>",
            )
        )
