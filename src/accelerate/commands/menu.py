# Copyright 2022 The HuggingFace Team and Brian Chao. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
A selection menu for the terminal, based on https://github.com/bchao1/bullet
"""

import builtins
import os
import shutil
import string
import sys
from contextlib import contextmanager
from typing import Optional

from ..utils.imports import _is_package_available


if os.name == "nt":
    import ctypes
    import msvcrt

    class CursorInfo(ctypes.Structure):
        _fields_ = [("size", ctypes.c_int), ("visible", ctypes.c_byte)]


TERMINAL_WIDTH, _ = shutil.get_terminal_size()

# Arrow keys are read as an escape sequence ending in A-D; the flag keeps them apart from these letters.
ARROW_KEY_FLAG = 1 << 8

KEYMAP = {
    "tab": ord("\t"),
    "newline": ord("\r"),
    "esc": 27,
    "up": 65 + ARROW_KEY_FLAG,
    "down": 66 + ARROW_KEY_FLAG,
    "right": 67 + ARROW_KEY_FLAG,
    "left": 68 + ARROW_KEY_FLAG,
    "mod_int": 91,
    "undefined": sys.maxsize,
    "interrupt": 3,
    "insert": 50,
    "delete": 51,
    "pg_up": 53,
    "pg_down": 54,
}

if sys.platform == "win32":
    WIN_CH_BUFFER = []
    WIN_KEYMAP = {
        b"\xe0H": KEYMAP["up"] - ARROW_KEY_FLAG,
        b"\x00H": KEYMAP["up"] - ARROW_KEY_FLAG,
        b"\xe0P": KEYMAP["down"] - ARROW_KEY_FLAG,
        b"\x00P": KEYMAP["down"] - ARROW_KEY_FLAG,
        b"\xe0M": KEYMAP["right"] - ARROW_KEY_FLAG,
        b"\x00M": KEYMAP["right"] - ARROW_KEY_FLAG,
        b"\xe0K": KEYMAP["left"] - ARROW_KEY_FLAG,
        b"\x00K": KEYMAP["left"] - ARROW_KEY_FLAG,
    }

in_colab = False
try:
    in_colab = _is_package_available("google.colab")
except ModuleNotFoundError:
    pass


def forceWrite(content, end=""):
    sys.stdout.write(str(content) + end)
    sys.stdout.flush()


def reset_cursor():
    forceWrite("\r")


def move_cursor(num_lines: int, direction: str):
    forceWrite(f"\033[{num_lines}{'A' if direction == 'UP' else 'B'}")


def clear_line():
    forceWrite(" " * TERMINAL_WIDTH)
    reset_cursor()


def _set_cursor_visible(visible):
    if os.name == "nt":
        ci = CursorInfo()
        handle = ctypes.windll.kernel32.GetStdHandle(-11)
        ctypes.windll.kernel32.GetConsoleCursorInfo(handle, ctypes.byref(ci))
        ci.visible = visible
        ctypes.windll.kernel32.SetConsoleCursorInfo(handle, ctypes.byref(ci))
    elif os.name == "posix":
        forceWrite("\033[?25h" if visible else "\033[?25l")


@contextmanager
def hide_cursor():
    try:
        _set_cursor_visible(False)
        yield
    finally:
        _set_cursor_visible(True)


def get_raw_chars():
    """Reads one character from the keyboard without waiting for a line."""
    if os.name == "nt":
        encoding = "mbcs"
        # Flush the keyboard buffer
        while msvcrt.kbhit():
            msvcrt.getch()
        if len(WIN_CH_BUFFER) == 0:
            # Read the keystroke
            ch = msvcrt.getch()

            # If it is a prefix char, get second part
            if ch in (b"\x00", b"\xe0"):
                ch2 = ch + msvcrt.getch()
                # Translate actual Win chars to bullet char types
                try:
                    chx = chr(WIN_KEYMAP[ch2])
                    WIN_CH_BUFFER.append(chr(KEYMAP["mod_int"]))
                    WIN_CH_BUFFER.append(chx)
                    if ord(chx) in (
                        KEYMAP["insert"] - 1 << 9,
                        KEYMAP["delete"] - 1 << 9,
                        KEYMAP["pg_up"] - 1 << 9,
                        KEYMAP["pg_down"] - 1 << 9,
                    ):
                        WIN_CH_BUFFER.append(chr(126))
                    ch = chr(KEYMAP["esc"])
                except KeyError:
                    ch = ch2[1]
            else:
                ch = ch.decode(encoding)
        else:
            ch = WIN_CH_BUFFER.pop(0)
    elif os.name == "posix":
        import termios
        import tty

        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            ch = sys.stdin.read(1)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    return ch


def get_character():
    """Reads a key: a printable character, an arrow key as chr(code of A-D + ARROW_KEY_FLAG), enter, ctrl-c,
    or KEYMAP["undefined"] for any other key."""
    char = get_raw_chars()
    code = ord(char)
    if code in (KEYMAP["interrupt"], KEYMAP["newline"]):
        return char
    if code == KEYMAP["esc"]:
        if ord(get_raw_chars()) != KEYMAP["mod_int"]:
            return get_raw_chars()
        key = ord(get_raw_chars())
        if KEYMAP["up"] <= key + ARROW_KEY_FLAG <= KEYMAP["left"]:
            return chr(key + ARROW_KEY_FLAG)
        return KEYMAP["undefined"]
    return char if char in string.printable else KEYMAP["undefined"]


class BulletMenu:
    def __init__(self, prompt: Optional[str] = None, choices: list = []):
        self.position = 0
        self.choices = choices
        self.prompt = prompt
        self.arrow_char = "*" if sys.platform == "win32" else "➔ "

    def write_choice(self, index, end: str = ""):
        if sys.platform != "win32":
            forceWrite(f"\033[32m{self.choices[index]}\033[0m", end)
        else:
            forceWrite(self.choices[index], end)

    def print_choice(self, index: int):
        if index == self.position:
            forceWrite(f" {self.arrow_char} ")
            self.write_choice(index)
        else:
            forceWrite(f"    {self.choices[index]}")
        reset_cursor()

    def move_to(self, position: int):
        old_position = self.position
        if position == old_position or not 0 <= position < len(self.choices):
            return
        self.position = position
        clear_line()
        self.print_choice(old_position)
        move_cursor(abs(position - old_position), "DOWN" if position > old_position else "UP")
        self.print_choice(position)

    def handle_input(self):
        """Handles one key; returns the index of the choice once it is selected with enter, else None."""
        char = get_character()
        if char == KEYMAP["undefined"]:
            return None
        key = ord(char)
        if key == KEYMAP["up"]:
            self.move_to(self.position - 1)
        elif key == KEYMAP["down"]:
            self.move_to(self.position + 1)
        elif key in (KEYMAP["newline"], KEYMAP["interrupt"]):
            move_cursor(len(self.choices) - self.position, "DOWN")
            if key == KEYMAP["interrupt"]:
                raise KeyboardInterrupt
            return self.position
        elif char in string.digits:
            self.move_to(int(char))

    def run(self, default_choice: int = 0):
        if self.prompt:
            reset_cursor()
            forceWrite("-" * TERMINAL_WIDTH)
            forceWrite(self.prompt, "\n")
            if in_colab:
                forceWrite("Please input a choice index (starting from 0), and press enter", "\n")
            else:
                forceWrite("Please select a choice using the arrow or number keys, and selecting with enter", "\n")
        self.position = default_choice
        for i in range(len(self.choices)):
            self.print_choice(i)
            forceWrite("\n")
        move_cursor(len(self.choices) - self.position, "UP")
        with hide_cursor():
            while True:
                if in_colab:
                    try:
                        choice = int(builtins.input())
                    except ValueError:
                        choice = default_choice
                else:
                    choice = self.handle_input()
                if choice is not None:
                    reset_cursor()
                    for _ in range(len(self.choices) + 1):
                        move_cursor(1, "UP")
                        clear_line()
                    self.write_choice(choice, "\n")
                    return choice
