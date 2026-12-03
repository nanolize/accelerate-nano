# Copyright 2022 The HuggingFace Team. All rights reserved.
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

"""What the program src/accelerate/commands/merge.py prints for its help and for a wrong command line."""

import os
import pathlib
import runpy
import sys


PROGRAM = "src/accelerate/commands/merge.py"


def program_path():
    if os.path.exists(PROGRAM):
        return PROGRAM
    return str(pathlib.Path(__file__).resolve().parents[3] / PROGRAM)


def run_program(*arguments):
    saved = sys.argv
    saved_columns = os.environ.get("COLUMNS")
    os.environ["COLUMNS"] = "200"
    sys.argv = ["merge.py"] + [str(argument) for argument in arguments]
    try:
        runpy.run_path(program_path(), run_name="__main__")
    finally:
        sys.argv = saved
        if saved_columns is None:
            os.environ.pop("COLUMNS")
        else:
            os.environ["COLUMNS"] = saved_columns


def scenario_help_option():
    run_program("--help")


def scenario_short_help_option():
    run_program("-h")


def scenario_no_arguments():
    run_program()


def scenario_checkpoint_directory_only():
    run_program("shards")


def scenario_options_without_paths():
    run_program("--unsafe_serialization", "--remove_checkpoint_dir")


def scenario_unknown_option():
    run_program("shards", "merged", "--safe_serialization")


def scenario_option_given_a_value():
    run_program("shards", "merged", "--unsafe_serialization=true")


def scenario_three_paths():
    run_program("shards", "merged", "third")
