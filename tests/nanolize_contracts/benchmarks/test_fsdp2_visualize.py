# Copyright 2025 The HuggingFace Team. All rights reserved.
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

"""Tests of the program benchmarks/fsdp2/visualize.py, run the way a user runs it.

The program reads four memory usage files from ``--dir`` and writes two plots there:
``allocated_memory.png`` and ``reserved_memory.png``.  The plots are compared by
their pixels, so nothing here depends on how the program is written.
"""

import json
import pathlib
import runpy
import sys

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image


PROGRAM = pathlib.Path(__file__).resolve().parents[3] / "benchmarks" / "fsdp2" / "visualize.py"

# The files the program reads, in the order of the colors it draws them with.
RUNS = [
    "torch_optimizer_before_fsdp_not_fixed",
    "torch_optimizer_before_fsdp_fixed",
    "torch_optimizer_after_fsdp",
    "accelerate",
]
COLORS = [(46, 204, 113), (231, 76, 60), (52, 152, 219), (241, 196, 15)]
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def series(timestamps, allocated, reserved):
    return {
        "timestamps": timestamps,
        "allocated_memory": allocated,
        "reserved_memory": reserved,
        "virtual_memory": [0.0 for item in timestamps],
    }


def default_data():
    return {
        RUNS[0]: series([0, 1, 2, 3, 4, 5, 6], [1, 9, 2, 8, 3, 7, 4], [2, 10, 3, 9, 4, 8, 5]),
        RUNS[1]: series([0, 1, 2, 3, 4, 5, 6], [6, 1, 7, 2, 8, 3, 9], [7, 2, 8, 3, 9, 4, 10]),
        RUNS[2]: series([0, 1, 2, 3, 4, 5, 6], [4, 4, 1, 6, 2, 9, 5], [5, 5, 2, 7, 3, 10, 6]),
        RUNS[3]: series([0, 1, 2, 3, 4, 5, 6], [2, 5, 9, 1, 7, 3, 8], [3, 6, 10, 2, 8, 4, 9]),
    }


def empty_data():
    return {name: series([], [], []) for name in RUNS}


def write_data(directory, data):
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in data.items():
        path = directory / f"{name}_memory_usage.json"
        path.write_text(json.dumps(content), encoding="utf-8")
    return directory


def run_program(*arguments):
    saved = sys.argv
    sys.argv = [str(PROGRAM), *arguments]
    try:
        runpy.run_path(str(PROGRAM), run_name="__main__")
    finally:
        sys.argv = saved
        plt.close("all")


def pixels(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def plots(directory):
    return pixels(directory / "allocated_memory.png"), pixels(directory / "reserved_memory.png")


def plot_data(directory, data, *arguments):
    write_data(directory, data)
    run_program("--dir", str(directory), *arguments)
    return plots(directory)


def color_count(image, color):
    return int(np.all(image == np.array(color, dtype=image.dtype), axis=-1).sum())


def same(first, second):
    return first.shape == second.shape and bool(np.array_equal(first, second))


def test_writes_the_two_plots_into_the_data_directory(tmp_path, capsys):
    directory = write_data(tmp_path / "data", default_data())

    run_program("--dir", str(directory))

    assert sorted(path.name for path in directory.iterdir()) == sorted(
        [f"{name}_memory_usage.json" for name in RUNS] + ["allocated_memory.png", "reserved_memory.png"]
    )
    for name in ("allocated_memory.png", "reserved_memory.png"):
        assert (directory / name).read_bytes()[:8] == PNG_SIGNATURE
        image = pixels(directory / name)
        height, width = image.shape[:2]
        # Both figures are three times as wide as they are high.
        assert height > 0
        assert width == 3 * height
    captured = capsys.readouterr()
    assert captured.out == ""
    # The data files are left as they were.
    for name, content in default_data().items():
        assert json.loads((directory / f"{name}_memory_usage.json").read_text(encoding="utf-8")) == content


def test_each_plot_reads_its_own_memory_series(tmp_path):
    allocated, reserved = plot_data(tmp_path / "first", default_data())

    changed = default_data()
    changed[RUNS[2]]["reserved_memory"] = [10, 1, 10, 1, 10, 1, 10]
    allocated_after, reserved_after = plot_data(tmp_path / "second", changed)
    assert same(allocated_after, allocated)
    assert not same(reserved_after, reserved)

    changed = default_data()
    changed[RUNS[1]]["allocated_memory"] = [9, 1, 9, 1, 9, 1, 9]
    allocated_after, reserved_after = plot_data(tmp_path / "third", changed)
    assert not same(allocated_after, allocated)
    assert same(reserved_after, reserved)


def test_virtual_memory_and_other_keys_are_not_plotted(tmp_path):
    allocated, reserved = plot_data(tmp_path / "first", default_data())

    changed = default_data()
    for index, name in enumerate(RUNS):
        changed[name]["virtual_memory"] = [100.0 * (index + 1) for item in range(7)]
        changed[name]["note"] = "ignored"
    allocated_after, reserved_after = plot_data(tmp_path / "second", changed)

    assert same(allocated_after, allocated)
    assert same(reserved_after, reserved)


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_each_run_is_drawn_in_its_own_color(tmp_path, index):
    blank_allocated, blank_reserved = plot_data(tmp_path / "blank", empty_data())
    # Every color is in the legend also when no line is drawn.
    for color in COLORS:
        assert color_count(blank_allocated, color) > 0
        assert color_count(blank_reserved, color) > 0

    data = empty_data()
    # A horizontal line, which holds pixels of exactly the line's color.
    data[RUNS[index]] = series([0, 1, 2, 3], [3, 3, 3, 3], [5, 5, 5, 5])
    allocated, reserved = plot_data(tmp_path / "one", data)

    for image, blank in ((allocated, blank_allocated), (reserved, blank_reserved)):
        for position, color in enumerate(COLORS):
            if position == index:
                assert color_count(image, color) > color_count(blank, color) + 100
            else:
                assert color_count(image, color) == color_count(blank, color)


def test_default_threshold_keeps_every_point(tmp_path):
    data = default_data()
    plain = plot_data(tmp_path / "plain", data)
    explicit = plot_data(tmp_path / "explicit", data, "--memory_threshold", "0")
    assert same(plain[0], explicit[0])
    assert same(plain[1], explicit[1])

    # A point less on one line gives another picture, so the comparison above shows something.
    shorter = default_data()
    shorter[RUNS[0]] = series([1, 2, 3, 4, 5, 6], [9, 2, 8, 3, 7, 4], [10, 3, 9, 4, 8, 5])
    other = plot_data(tmp_path / "shorter", shorter)
    assert not same(other[0], plain[0])
    assert not same(other[1], plain[1])


def test_threshold_drops_low_points_of_the_first_half(tmp_path):
    raw = {
        # allocated: indices 0 and 2 are below 5 and in the first half; index 1 is exactly 5.
        RUNS[0]: series([0, 1, 2, 3, 4, 5], [1, 5, 2, 1, 9, 3], [4, 9, 1, 2, 8, 0]),
        RUNS[1]: series([0, 1, 2, 3, 4, 5], [8, 7, 6, 2, 9, 1], [4.9, 5.1, 3, 6, 2, 7]),
        RUNS[2]: series([0, 1, 2, 3, 4, 5], [0, 0, 0, 4, 6, 2], [9, 8, 7, 1, 2, 3]),
        RUNS[3]: series([0, 1, 2, 3, 4, 5], [4, 6, 4, 6, 4, 6], [1, 2, 3, 4, 5, 6]),
    }
    # What is left when the points among the first three that lie below 5 are dropped,
    # for the allocated and for the reserved series each on its own.
    allocated_left = {
        RUNS[0]: series([1, 3, 4, 5], [5, 1, 9, 3], [0, 0, 0, 0]),
        RUNS[1]: series([0, 1, 2, 3, 4, 5], [8, 7, 6, 2, 9, 1], [0, 0, 0, 0, 0, 0]),
        RUNS[2]: series([3, 4, 5], [4, 6, 2], [0, 0, 0]),
        RUNS[3]: series([1, 3, 4, 5], [6, 6, 4, 6], [0, 0, 0, 0]),
    }
    reserved_left = {
        RUNS[0]: series([1, 3, 4, 5], [0, 0, 0, 0], [9, 2, 8, 0]),
        RUNS[1]: series([1, 3, 4, 5], [0, 0, 0, 0], [5.1, 6, 2, 7]),
        RUNS[2]: series([0, 1, 2, 3, 4, 5], [0, 0, 0, 0, 0, 0], [9, 8, 7, 1, 2, 3]),
        RUNS[3]: series([3, 4, 5], [0, 0, 0], [4, 5, 6]),
    }

    filtered = plot_data(tmp_path / "filtered", raw, "--memory_threshold", "5", "--filter_partition", "0.5")
    unfiltered = plot_data(tmp_path / "unfiltered", raw)
    expected_allocated = plot_data(tmp_path / "allocated", allocated_left)[0]
    expected_reserved = plot_data(tmp_path / "reserved", reserved_left)[1]

    assert same(filtered[0], expected_allocated)
    assert same(filtered[1], expected_reserved)
    assert not same(filtered[0], unfiltered[0])
    assert not same(filtered[1], unfiltered[1])


def test_default_partition_is_the_first_third(tmp_path):
    # Seven points: only the first two (int(7 / 3)) can be dropped.
    raw = {
        RUNS[0]: series([0, 1, 2, 3, 4, 5, 6], [1, 2, 3, 9, 1, 8, 2], [2, 9, 1, 8, 2, 7, 3]),
        RUNS[1]: series([0, 1, 2, 3, 4, 5, 6], [7, 1, 2, 9, 3, 8, 1], [1, 1, 1, 6, 2, 9, 3]),
        RUNS[2]: series([0, 1, 2, 3, 4, 5, 6], [9, 8, 1, 7, 2, 6, 3], [8, 2, 9, 3, 7, 1, 6]),
        RUNS[3]: series([0, 1, 2, 3, 4, 5, 6], [2, 7, 1, 8, 2, 9, 3], [6, 7, 2, 8, 1, 9, 2]),
    }
    allocated_left = {
        RUNS[0]: series([2, 3, 4, 5, 6], [3, 9, 1, 8, 2], [0, 0, 0, 0, 0]),
        RUNS[1]: series([0, 2, 3, 4, 5, 6], [7, 2, 9, 3, 8, 1], [0, 0, 0, 0, 0, 0]),
        RUNS[2]: series([0, 1, 2, 3, 4, 5, 6], [9, 8, 1, 7, 2, 6, 3], [0, 0, 0, 0, 0, 0, 0]),
        RUNS[3]: series([1, 2, 3, 4, 5, 6], [7, 1, 8, 2, 9, 3], [0, 0, 0, 0, 0, 0]),
    }
    reserved_left = {
        RUNS[0]: series([1, 2, 3, 4, 5, 6], [0, 0, 0, 0, 0, 0], [9, 1, 8, 2, 7, 3]),
        RUNS[1]: series([2, 3, 4, 5, 6], [0, 0, 0, 0, 0], [1, 6, 2, 9, 3]),
        RUNS[2]: series([0, 2, 3, 4, 5, 6], [0, 0, 0, 0, 0, 0], [8, 9, 3, 7, 1, 6]),
        RUNS[3]: series([0, 1, 2, 3, 4, 5, 6], [0, 0, 0, 0, 0, 0, 0], [6, 7, 2, 8, 1, 9, 2]),
    }

    filtered = plot_data(tmp_path / "filtered", raw, "--memory_threshold", "5")
    expected_allocated = plot_data(tmp_path / "allocated", allocated_left)[0]
    expected_reserved = plot_data(tmp_path / "reserved", reserved_left)[1]

    assert same(filtered[0], expected_allocated)
    assert same(filtered[1], expected_reserved)


def test_partition_of_zero_filters_nothing(tmp_path):
    data = default_data()
    plain = plot_data(tmp_path / "plain", data)
    filtered = plot_data(tmp_path / "filtered", data, "--memory_threshold", "1000", "--filter_partition", "0")
    assert same(filtered[0], plain[0])
    assert same(filtered[1], plain[1])


def test_partition_of_one_filters_every_low_point(tmp_path):
    blank = plot_data(tmp_path / "blank", empty_data())
    plain = plot_data(tmp_path / "plain", default_data())
    filtered = plot_data(
        tmp_path / "filtered", default_data(), "--memory_threshold", "1000", "--filter_partition", "1.0"
    )
    # Every point lies below the threshold, so the plots are those of files without points.
    assert same(filtered[0], blank[0])
    assert same(filtered[1], blank[1])
    assert not same(plain[0], blank[0])
    assert not same(plain[1], blank[1])


def test_second_run_overwrites_the_plots(tmp_path):
    directory = tmp_path / "data"
    first = plot_data(directory, default_data())
    again = plot_data(directory, default_data())
    assert same(again[0], first[0])
    assert same(again[1], first[1])

    changed = default_data()
    changed[RUNS[3]] = series([0, 1, 2], [9, 1, 9], [1, 9, 1])
    second = plot_data(directory, changed)
    fresh = plot_data(tmp_path / "fresh", changed)
    assert same(second[0], fresh[0])
    assert same(second[1], fresh[1])
    assert not same(second[0], first[0])
    assert not same(second[1], first[1])
    assert sorted(path.name for path in directory.iterdir() if path.suffix == ".png") == [
        "allocated_memory.png",
        "reserved_memory.png",
    ]


@pytest.mark.parametrize("missing", RUNS)
def test_missing_data_file_is_an_error_and_writes_no_plot(tmp_path, missing):
    directory = write_data(tmp_path / "data", default_data())
    (directory / f"{missing}_memory_usage.json").unlink()

    with pytest.raises(FileNotFoundError) as caught:
        run_program("--dir", str(directory))

    assert pathlib.Path(caught.value.filename).name == f"{missing}_memory_usage.json"
    assert sorted(path.name for path in directory.iterdir() if path.suffix == ".png") == []


@pytest.mark.parametrize("key", ["timestamps", "allocated_memory", "reserved_memory"])
def test_missing_series_is_a_key_error(tmp_path, key):
    data = default_data()
    del data[RUNS[0]][key]
    directory = write_data(tmp_path / "data", data)

    with pytest.raises(KeyError) as caught:
        run_program("--dir", str(directory))

    assert caught.value.args == (key,)
    assert sorted(path.name for path in directory.iterdir() if path.suffix == ".png") == []


def test_help_names_the_options(tmp_path, capsys):
    with pytest.raises(SystemExit) as caught:
        run_program("--help")

    assert caught.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    for option in ("--dir", "--memory_threshold", "--filter_partition"):
        assert option in text
    assert "Directory containing the memory usage data" in text
    assert "Partition to drop data from that are below the memory threshold" in text


@pytest.mark.parametrize(
    "arguments, message",
    [
        (["--memory_threshold", "2.5"], "argument --memory_threshold: invalid int value: '2.5'"),
        (["--filter_partition", "half"], "argument --filter_partition: invalid float value: 'half'"),
        (["--unknown_option", "1"], "unrecognized arguments: --unknown_option 1"),
    ],
)
def test_bad_arguments_exit_with_status_two(tmp_path, capsys, arguments, message):
    directory = write_data(tmp_path / "data", default_data())

    with pytest.raises(SystemExit) as caught:
        run_program("--dir", str(directory), *arguments)

    assert caught.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert message in captured.err
    assert sorted(path.name for path in directory.iterdir() if path.suffix == ".png") == []
