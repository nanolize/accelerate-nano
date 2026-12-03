# Copyright 2022 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
from types import SimpleNamespace

from manim import *


def cells(n, direction, side=0.5):
    return VGroup(*[Rectangle(height=side, width=side) for _ in range(n)]).arrange(direction, buff=0)


def columns(side=0.5):
    return VGroup(cells(6, UP, side), cells(6, UP, side)).arrange(RIGHT, buff=0)


def labeled(body, label, at=None, buff=0.5):
    group = Group(body, Text(label, font_size=24)).arrange(DOWN, buff=buff, aligned_edge=DOWN)
    return group if at is None else group.move_to(at)


def disk():
    return labeled(columns(0.25), "Disk", [-4, -1.25, 0])


def block(color, opacity, height=0.46, width=0.46):
    return Rectangle(height=height, width=width).set_stroke(width=0.0).set_fill(color, opacity=opacity)


def caption(markup):
    return MarkupText(markup, font_size=24).move_to([2, 2, 0])


def legend():
    text = MarkupText(f"<b>Key:</b>\n\n<span fgcolor='{YELLOW}'>●</span> Empty Model", font_size=18)
    return text.move_to([-5, 2.4, 0]), Square(side_length=2.2).move_to([-5, 2, 0])


def pack_skeleton(pieces, cell):
    """Arranges six pieces as two rows of three in the bottom left corner of `cell`."""
    for i, piece in enumerate(pieces):
        if i % 3:
            piece.next_to(pieces[i - 1], direction=RIGHT, buff=0.0)
        elif i:
            piece.next_to(pieces[0], direction=UP, buff=0.0)
        else:
            piece.next_to(cell.get_corner(DOWN + LEFT), buff=0.02, direction=UP).shift(0.1 * RIGHT)


def opening_frame(scene, skeleton=True):
    """Adds the frame stage 1 ends on. `checkpoint_key` is the one returned mobject that is not added."""
    cpu, gpu, model = columns(), cells(4, UP), cells(6, RIGHT)
    key_text, key = legend()
    scene.add(
        labeled(cpu, "CPU", [-2.5, -0.5, 0]),
        labeled(gpu, "GPU", [-1, -1, 0]),
        labeled(model, "Model", [3, -1, 0]),
        key_text,
        key,
    )
    pieces = []
    if skeleton:
        model.set_stroke(YELLOW)
        pieces = [block(YELLOW, 0.7, 0.46 / 4, 0.46 / 3) for _ in range(6)]
        pack_skeleton(pieces, cpu[0][0])
        scene.add(*pieces)
    checkpoint_key = MarkupText(f"<span fgcolor='{BLUE}'>●</span> Checkpoint", font_size=18).next_to(
        key_text, DOWN * 2.4, aligned_edge=key_text.get_left()
    )
    return SimpleNamespace(cpu=cpu, gpu=gpu, model=model, skeleton=pieces, checkpoint_key=checkpoint_key)


def loaded_checkpoint(cpu, buff=0.5):
    """Returns the labelled checkpoint cells, a fill for each and the CPU cell each fill is loaded into."""
    checkpoint = labeled(cells(6, RIGHT), "Loaded Checkpoint", [3, 0.5, 0], buff)
    return checkpoint, [block(BLUE, 0.7).move_to(cell) for cell in checkpoint[0]], [*cpu[0][1:], cpu[1][0]]
