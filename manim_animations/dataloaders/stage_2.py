# Copyright 2024 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
import os
import sys

from manim import *

sys.path.insert(0, os.path.dirname(__file__))  # only the manim CLI adds it itself
from loader_layout import boxes, dataset, labeled, note, snippet, tile


def stack_pairs(mobjects, anchor):
    """Animations moving the mobjects in pairs onto the top left of `anchor`, each pair below the one before."""
    for i, mobject in enumerate(mobjects):
        target = mobject.generate_target()
        if i % 2:
            target.next_to(mobjects[i - 1].target, direction=RIGHT, buff=0.01)
        else:
            target.next_to(anchor, buff=-0.25 * (i // 2 + 1), direction=UP, aligned_edge=LEFT)
    return [MoveToTarget(mobject, run_time=1.5) for mobject in mobjects]


class Stage2(Scene):
    def construct(self):
        data = dataset(["green"] * 4)
        dataloader = labeled(Rectangle(color="red", height=2, width=2), "DataLoader", 24, 0.5).move_to([1, 0, 0])
        sampler = labeled(Rectangle(color="blue", height=1, width=1), "Sampler").move_to([0.75, 0.25, 0])
        gpus = boxes("white", "GPU {}", 4)
        code = snippet("dataloader = DataLoader(...)\nfor batch in dataloader():\n\t...")
        self.add(data, code, dataloader, sampler, *gpus)
        self.play(
            *[Create(gpu[0], run_time=0.5) for gpu in gpus],
            *[Create(group[0], run_time=1) for group in (data, sampler, dataloader)],
        )

        step = note(
            "Without any special care, \nthe same data is sent though each sampler, \n"
            "and the same samples are spit out on each GPU",
            [0, -2.5, 0],
        )
        self.play(Write(step, run_time=4))

        top_row = data[0][-1]
        tiles = [tile("BLUE_E").move_to(cell) for cell in top_row]
        to_sampler = stack_pairs(tiles, sampler)
        self.play(*[cell.animate(run_time=0.5).set_stroke("BLUE_E") for cell in top_row])
        self.play(*to_sampler)
        self.wait()
        # The last GPU receives the tiles themselves, the others copies.
        self.play(
            *[
                move
                for gpu in gpus
                for move in stack_pairs(tiles if gpu is gpus[-1] else [t.copy() for t in tiles], gpu[0])
            ]
        )

        self.remove(step)
        step = note(
            "This behavior is undesireable, because we want\neach GPU to see different data for efficient training.",
            [0, -2.5, 0],
        )
        self.play(Write(step, run_time=2.5))
        self.wait()
