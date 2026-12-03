# Copyright 2024 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
from manim import *

import random  # isort: skip (after the star import, which must not replace it)

ROW_COLORS = ["BLUE_E", "DARK_BROWN", "GOLD_E", "GRAY_A"]


def title_card(scene):
    text = Paragraph(
        "Distributed Training,\nHugging Face Accelerate,\nand PyTorch DataLoaders\n\nHow do they all interact?",
        font_size=36,
        line_spacing=1,
        alignment="center",
        weight=BOLD,
    )
    scene.add(ImageMobject("mascot_bookie.png").scale(0.35).move_to([-3.75, -1, 0]), text.move_to([1.75, 0.5, 0]))


def labeled(body, label, font_size=12, buff=0.25):
    return Group(body, Text(label, font_size=font_size)).arrange(DOWN, buff=buff, aligned_edge=DOWN)


def dataset(colors=ROW_COLORS):
    """A labelled grid with one row of eight cells per color; the first row is the lowest."""
    rows = [
        VGroup(*[Rectangle(height=0.25, width=0.25, color=color) for _ in range(8)]).arrange(RIGHT, buff=0)
        for color in colors
    ]
    return labeled(VGroup(*rows).arrange(UP, buff=0), "Dataset", 24, 0.5).move_to([-2, 0, 0])


def snippet(code):
    return Code(
        code=code,
        tab_width=4,
        background="window",
        language="Python",
        font="Monospace",
        font_size=14,
        corner_radius=0.2,
        insert_line_no=False,
        line_spacing=0.75,
        style=Code.styles_list[1],
    ).move_to([-3.5, 2.5, 0])


def boxes(color, label, x, height=1, width=1):
    """One labelled rectangle per GPU in a column at `x`; `label` is formatted with the GPU's number."""
    return [
        labeled(Rectangle(color=color, height=height, width=width), label.format(n + 1)).move_to([x, 2 - 1.5 * n, 0])
        for n in range(4)
    ]


def note(markup, at):
    return MarkupText(markup, font_size=18).move_to(at)


def stacked_notes(font_size, *markups):
    notes = [MarkupText(markups[0], font_size=font_size).move_to([0, 1.5, 0])]
    for markup in markups[1:]:
        notes.append(MarkupText(markup, font_size=font_size).next_to(notes[-1], direction=DOWN, aligned_edge=LEFT))
    return notes


def tile(color, height=0.23):
    return Rectangle(height=height, width=0.23).set_stroke(width=0.0).set_fill(color, opacity=0.7)


def sharded_frame(scene, code, sampler_size=(1, 1), output_size=(1, 1)):
    """Adds the dataset, the code and a sampler and an output per GPU, sizes being (height, width).

    Returns the dataset rows and the sampler and output rectangles.
    """
    data = dataset()
    samplers = boxes("blue", "Sampler GPU {}", 2, *sampler_size)
    outputs = boxes("white", "Output GPU {}", 4.5, *output_size)
    scene.add(data, snippet(code), *samplers, *outputs)
    return data[0], [group[0] for group in samplers], [group[0] for group in outputs]


def tiles_over(rows, height=0.23):
    return [[tile(color, height).move_to(cell) for cell in row] for row, color in zip(rows, ROW_COLORS)]


def highlight(rows):
    return [cell.animate(run_time=0.5).set_stroke(color) for row, color in zip(rows, ROW_COLORS) for cell in row]


def pack(mobjects, corner, direction, buff, lifts, height=None):
    """Animations moving the mobjects into rows of four that start `direction` of `corner`.

    Row r is shifted up by lifts[r]; `height` stretches the mobjects on the way.
    """
    for j, mobject in enumerate(mobjects):
        target = mobject.generate_target()
        if height:
            target.stretch_to_fit_height(height)
        if j % 4:
            target.next_to(mobjects[j - 1].target, direction=RIGHT, buff=buff)
        else:
            target.next_to(corner, buff=buff, direction=direction).shift(lifts[j // 4] * UP)
    return [MoveToTarget(mobject, run_time=1.5) for mobject in mobjects]


def shard_demo(scene, rows, samplers, outputs, caption, caption_at, shuffle=False):
    """Row i of the dataset travels to sampler 3 - i and on to its output, in random order if `shuffle`."""

    def moves(tiles, boxes):
        return [
            move
            for i, row in enumerate(tiles)
            for move in pack(row, boxes[3 - i].get_corner(UP + LEFT), RIGHT + DOWN, 0.02, (0, -0.25))
        ]

    tiles = tiles_over(rows)
    to_samplers = moves(tiles, samplers)
    scene.play(Write(note(caption, caption_at), run_time=3))
    scene.play(*highlight(rows))
    scene.play(*to_samplers)
    scene.wait(duration=0.5)
    scene.play(*moves([random.sample(row, 8) for row in tiles] if shuffle else tiles, outputs))
    scene.wait()
