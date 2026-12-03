# Copyright 2026 The HuggingFace Team. All rights reserved.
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
"""gather_data and estimate_command for a model name that cannot be a Hub repo id.

Such a name is refused with a ValueError before the Hub is asked, so these run without a network.
"""

import argparse

import pytest

from accelerate.commands.estimate import estimate_command, estimate_command_parser, gather_data


NOT_REPO_IDS = [
    # More than a namespace and a name.
    "org/sub/model",
    "/tmp/some/local/dir",
    # Characters a repo id cannot hold.
    "not a repo id!",
    # Forbidden sequences and endings.
    "foo--bar",
    "foo..bar",
    "model.git",
    ".hidden",
    # Longer than the 96 characters a repo id may have.
    "x" * 97,
]


@pytest.mark.parametrize("model_name", NOT_REPO_IDS)
def test_gather_data_raises_value_error(model_name):
    args = estimate_command_parser().parse_args([model_name])
    with pytest.raises(ValueError):
        gather_data(args)


@pytest.mark.parametrize("model_name", NOT_REPO_IDS)
def test_estimate_command_raises_value_error_and_prints_nothing(model_name, capsys):
    args = estimate_command_parser().parse_args([model_name, "--dtypes", "float32"])
    with pytest.raises(ValueError):
        estimate_command(args)
    captured = capsys.readouterr()
    # Neither a table nor the note that a config is being loaded.
    assert captured.out == ""


def test_empty_model_name_raises_value_error(capsys):
    args = argparse.Namespace(model_name="", library_name=None, trust_remote_code=False, dtypes=["float32"])
    with pytest.raises(ValueError):
        gather_data(args)
    with pytest.raises(ValueError):
        estimate_command(args)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("library", ["timm", "transformers"])
def test_library_name_does_not_turn_the_error_into_a_missing_model(library, capsys):
    # A model that a library does not find in its repo is reported as RuntimeError("Tried to load ...");
    # a name that is no repo id is not such a case, whichever library is named.
    args = estimate_command_parser().parse_args(["org/sub/model", "--library_name", library])
    with pytest.raises(ValueError) as excinfo:
        gather_data(args)
    assert not isinstance(excinfo.value, RuntimeError)
    assert not str(excinfo.value).startswith("Tried to load")
    with pytest.raises(ValueError):
        estimate_command(args)
    assert capsys.readouterr().out == ""


def test_plain_namespace_is_accepted_as_args():
    args = argparse.Namespace(
        model_name="org/sub/model", library_name=None, trust_remote_code=True, dtypes=["int8", "int4"]
    )
    with pytest.raises(ValueError):
        gather_data(args)
    # The arguments are read and left as they were.
    assert args.model_name == "org/sub/model"
    assert args.library_name is None
    assert args.trust_remote_code is True
    assert args.dtypes == ["int8", "int4"]


def test_same_call_repeated_fails_the_same_way(capsys):
    args = estimate_command_parser().parse_args(["org/sub/model"])
    for _ in range(2):
        with pytest.raises(ValueError):
            gather_data(args)
        with pytest.raises(ValueError):
            estimate_command(args)
    assert capsys.readouterr().out == ""
    assert args.dtypes == ["float32", "float16", "int8", "int4"]


def test_through_the_estimate_memory_subcommand(capsys):
    root = argparse.ArgumentParser(prog="accelerate")
    estimate_command_parser(root.add_subparsers())
    args = root.parse_args(["estimate-memory", "org/sub/model", "--dtypes", "float16"])
    with pytest.raises(ValueError):
        args.func(args)
    assert capsys.readouterr().out == ""
