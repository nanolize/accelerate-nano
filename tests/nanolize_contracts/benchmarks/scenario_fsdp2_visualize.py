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

"""Scenarios of the program benchmarks/fsdp2/visualize.py: one input each, no expected value."""

import json
import pathlib
import runpy
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


PROGRAM = pathlib.Path(__file__).resolve().parents[3] / "benchmarks" / "fsdp2" / "visualize.py"
RUNS = [
    "torch_optimizer_before_fsdp_not_fixed",
    "torch_optimizer_before_fsdp_fixed",
    "torch_optimizer_after_fsdp",
    "accelerate",
]


def series(timestamps, allocated, reserved):
    return {"timestamps": timestamps, "allocated_memory": allocated, "reserved_memory": reserved}


def same_series(content):
    return dict.fromkeys(RUNS, content)


def write_data(directory, data):
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in data.items():
        (directory / f"{name}_memory_usage.json").write_text(json.dumps(content), encoding="utf-8")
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


def plot_data(directory, data, *arguments):
    write_data(directory, data)
    run_program("--dir", str(directory), *arguments)
    return pixels(directory / "allocated_memory.png"), pixels(directory / "reserved_memory.png")


def same(first, second):
    return [bool(one.shape == other.shape and np.array_equal(one, other)) for one, other in zip(first, second)]


def png_names(directory):
    return sorted(path.name for path in directory.iterdir() if path.suffix == ".png")


def scenario_dir_option_omitted():
    try:
        run_program()
    except FileNotFoundError as error:
        # The directory the program looked in, as it wrote it.
        return ["FileNotFoundError", str(pathlib.Path(error.filename).parent)]
    return "no error"


def scenario_data_directory_empty(tmp_path):
    try:
        run_program("--dir", str(tmp_path))
    except FileNotFoundError as error:
        asked = pathlib.Path(error.filename).name
        return ["FileNotFoundError", asked.endswith("_memory_usage.json"), png_names(tmp_path)]
    return "no error"


def scenario_data_files_added_one_by_one(tmp_path):
    content = series([0, 1, 2], [1, 3, 2], [2, 4, 3])
    asked = []
    for attempt in range(6):
        try:
            run_program("--dir", str(tmp_path))
        except FileNotFoundError as error:
            name = pathlib.Path(error.filename).name
            asked.append(name)
            (tmp_path / name).write_text(json.dumps(content), encoding="utf-8")
        else:
            break
    # The order in which the program opens its files is not shown, only which ones it asked for.
    return [sorted(asked), sorted(path.name for path in tmp_path.iterdir())]


def scenario_value_equal_to_threshold_in_first_third(tmp_path):
    data = same_series(series([0, 1, 2, 3, 4, 5], [5, 5, 9, 2, 8, 3], [5, 5, 1, 9, 2, 7]))
    plain = plot_data(tmp_path / "plain", data)
    at_threshold = plot_data(tmp_path / "at", data, "--memory_threshold", "5")
    above = plot_data(tmp_path / "above", data, "--memory_threshold", "6")
    return {
        "threshold 5 same as unfiltered": same(at_threshold, plain),
        "threshold 6 same as unfiltered": same(above, plain),
    }


def scenario_negative_memory_with_default_threshold(tmp_path):
    raw = same_series(series([0, 1, 2, 3, 4, 5], [-1, -2, 3, -4, 5, 2], [-3, 1, -2, 6, -1, 4]))
    dropped = same_series(series([2, 3, 4, 5], [3, -4, 5, 2], [0, 0, 0, 0]))
    dropped_reserved = same_series(series([1, 2, 3, 4, 5], [0, 0, 0, 0, 0], [1, -2, 6, -1, 4]))
    result = plot_data(tmp_path / "raw", raw)
    expected = (plot_data(tmp_path / "a", dropped)[0], plot_data(tmp_path / "r", dropped_reserved)[1])
    return {"negative points of the first third dropped": same(result, expected)}


def scenario_negative_filter_partition(tmp_path):
    data = same_series(series([0, 1, 2, 3, 4, 5], [1, 9, 2, 8, 3, 7], [2, 8, 1, 9, 4, 6]))
    plain = plot_data(tmp_path / "plain", data)
    filtered = plot_data(tmp_path / "f", data, "--memory_threshold", "100", "--filter_partition", "-1")
    return {"same as unfiltered": same(filtered, plain)}


def scenario_filter_partition_above_one(tmp_path):
    data = same_series(series([0, 1, 2, 3, 4, 5], [1, 9, 2, 8, 3, 7], [2, 8, 1, 9, 4, 6]))
    kept = same_series(series([1, 3, 5], [9, 8, 7], [0, 0, 0]))
    kept_reserved = same_series(series([1, 3, 5], [0, 0, 0], [8, 9, 6]))
    filtered = plot_data(tmp_path / "f", data, "--memory_threshold", "5", "--filter_partition", "2.5")
    expected = (plot_data(tmp_path / "a", kept)[0], plot_data(tmp_path / "r", kept_reserved)[1])
    return {"low points dropped everywhere": same(filtered, expected)}


def scenario_more_timestamps_than_memory_values(tmp_path):
    data = same_series(series([0, 1, 2, 3, 4, 5], [1, 9, 2], [2, 8, 1]))
    short = same_series(series([0, 1, 2], [1, 9, 2], [2, 8, 1]))
    result = plot_data(tmp_path / "long", data)
    return {"same as three points": same(result, plot_data(tmp_path / "short", short))}


def scenario_more_memory_values_than_timestamps(tmp_path):
    data = same_series(series([0, 1, 2], [1, 9, 2, 8, 3, 7], [2, 8, 1, 9, 4, 6]))
    short = same_series(series([0, 1, 2], [1, 9, 2], [2, 8, 1]))
    result = plot_data(tmp_path / "long", data)
    return {"same as three points": same(result, plot_data(tmp_path / "short", short))}


def scenario_data_file_holds_a_list(tmp_path):
    write_data(tmp_path, same_series(series([0, 1], [1, 2], [2, 3])))
    (tmp_path / "accelerate_memory_usage.json").write_text("[1, 2, 3]", encoding="utf-8")
    try:
        run_program("--dir", str(tmp_path))
    except TypeError as error:
        return [type(error).__name__, png_names(tmp_path)]
    return ["no error", png_names(tmp_path)]


def scenario_data_file_is_not_json(tmp_path):
    write_data(tmp_path, same_series(series([0, 1], [1, 2], [2, 3])))
    (tmp_path / "torch_optimizer_after_fsdp_memory_usage.json").write_text("not json", encoding="utf-8")
    try:
        run_program("--dir", str(tmp_path))
    except ValueError as error:
        return [isinstance(error, json.JSONDecodeError), png_names(tmp_path)]
    return ["no error", png_names(tmp_path)]


def scenario_single_point_per_run(tmp_path):
    plot_data(tmp_path, same_series(series([0], [1], [2])))
    return sorted(path.name for path in tmp_path.iterdir())
