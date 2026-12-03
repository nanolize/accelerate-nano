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
"""estimate_command_parser: the options of `accelerate estimate-memory`."""

import argparse

import pytest

from accelerate.commands.estimate import estimate_command, estimate_command_parser


ALL_DTYPES = ["float32", "float16", "int8", "int4"]


def test_standalone_parser_defaults():
    parser = estimate_command_parser()
    assert isinstance(parser, argparse.ArgumentParser)
    assert parser.description == "Model size estimator for fitting a model onto device(e.g. cuda, xpu) memory."
    args = parser.parse_args(["bert-base-cased"])
    assert args.model_name == "bert-base-cased"
    assert args.library_name is None
    assert args.dtypes == ALL_DTYPES
    assert args.trust_remote_code is False
    # Only a parser that is registered as a subcommand carries the function to run.
    assert not hasattr(args, "func")


def test_calling_without_argument_is_calling_with_none():
    args = estimate_command_parser(None).parse_args(["m"])
    assert args.model_name == "m"
    assert args.dtypes == ALL_DTYPES
    assert not hasattr(args, "func")


def test_model_name_stays_a_string():
    args = estimate_command_parser().parse_args(["123"])
    assert args.model_name == "123"


def test_all_options_given():
    parser = estimate_command_parser()
    args = parser.parse_args(
        ["timm/resnet50.a1_in1k", "--library_name", "timm", "--dtypes", "float16", "--trust_remote_code"]
    )
    assert args.model_name == "timm/resnet50.a1_in1k"
    assert args.library_name == "timm"
    assert args.dtypes == ["float16"]
    assert args.trust_remote_code is True


def test_options_before_the_model_name():
    parser = estimate_command_parser()
    args = parser.parse_args(["--trust_remote_code", "--library_name", "transformers", "bert-base-cased"])
    assert args.model_name == "bert-base-cased"
    assert args.library_name == "transformers"
    assert args.trust_remote_code is True
    assert args.dtypes == ALL_DTYPES


@pytest.mark.parametrize("library", ["timm", "transformers"])
def test_library_name_choices(library):
    args = estimate_command_parser().parse_args(["m", "--library_name", library])
    assert args.library_name == library


def test_dashed_spellings_of_the_options_on_the_standalone_parser():
    parser = estimate_command_parser()
    args = parser.parse_args(["m", "--library-name", "transformers", "--trust-remote-code"])
    assert args.library_name == "transformers"
    assert args.trust_remote_code is True


@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_single_dtype(dtype):
    args = estimate_command_parser().parse_args(["m", "--dtypes", dtype])
    assert args.dtypes == [dtype]


def test_dtypes_keep_order_and_repeats():
    parser = estimate_command_parser()
    args = parser.parse_args(["m", "--dtypes", "int4", "float32", "int4", "int8", "float16"])
    assert args.dtypes == ["int4", "float32", "int4", "int8", "float16"]


def test_parsing_twice_does_not_carry_values_over():
    parser = estimate_command_parser()
    first = parser.parse_args(["first", "--dtypes", "int8", "--trust_remote_code", "--library_name", "timm"])
    second = parser.parse_args(["second"])
    assert first.model_name == "first"
    assert first.dtypes == ["int8"]
    assert first.trust_remote_code is True
    assert first.library_name == "timm"
    assert second.model_name == "second"
    assert second.dtypes == ALL_DTYPES
    assert second.trust_remote_code is False
    assert second.library_name is None


@pytest.mark.parametrize(
    "argv, named",
    [
        # The model name is required.
        ([], "model_name"),
        (["--trust_remote_code"], "model_name"),
        # Values outside the choices.
        (["m", "--dtypes", "float64"], "float64"),
        (["m", "--dtypes", "float32", "bfloat16"], "bfloat16"),
        (["m", "--dtypes", "FLOAT32"], "FLOAT32"),
        (["m", "--library_name", "diffusers"], "diffusers"),
        # --dtypes takes at least one value, and takes the model name for one when it comes first.
        (["m", "--dtypes"], "--dtypes"),
        (["--dtypes", "float32", "m"], "'m'"),
        # --library_name takes exactly one value.
        (["m", "--library_name"], "--library_name"),
        # --trust_remote_code takes none, and an unknown option is refused.
        (["m", "--bogus"], "--bogus"),
        (["m", "extra"], "extra"),
    ],
)
def test_rejected_command_lines_exit_with_status_2(argv, named, capsys):
    parser = estimate_command_parser()
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(argv)
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert named in captured.err


def test_registered_as_estimate_memory_subcommand():
    root = argparse.ArgumentParser(prog="accelerate")
    subparsers = root.add_subparsers()
    parser = estimate_command_parser(subparsers)
    assert isinstance(parser, argparse.ArgumentParser)

    args = root.parse_args(["estimate-memory", "bert-base-cased"])
    assert args.func == estimate_command
    assert args.model_name == "bert-base-cased"
    assert args.library_name is None
    assert args.dtypes == ALL_DTYPES
    assert args.trust_remote_code is False

    args = root.parse_args(
        ["estimate-memory", "m", "--dtypes", "int8", "int4", "--library_name", "timm", "--trust_remote_code"]
    )
    assert args.func == estimate_command
    assert args.model_name == "m"
    assert args.dtypes == ["int8", "int4"]
    assert args.library_name == "timm"
    assert args.trust_remote_code is True


def test_returned_subparser_parses_the_command_arguments():
    root = argparse.ArgumentParser(prog="accelerate")
    parser = estimate_command_parser(root.add_subparsers())
    args = parser.parse_args(["m", "--dtypes", "float16"])
    assert args.func == estimate_command
    assert args.model_name == "m"
    assert args.dtypes == ["float16"]


def test_subcommand_is_known_by_no_other_name(capsys):
    root = argparse.ArgumentParser(prog="accelerate")
    estimate_command_parser(root.add_subparsers())
    with pytest.raises(SystemExit) as excinfo:
        root.parse_args(["estimate", "m"])
    assert excinfo.value.code == 2
    assert "estimate-memory" in capsys.readouterr().err


def test_subcommand_rejects_what_the_standalone_parser_rejects(capsys):
    root = argparse.ArgumentParser(prog="accelerate")
    estimate_command_parser(root.add_subparsers())
    for argv, named in (
        (["estimate-memory"], "model_name"),
        (["estimate-memory", "m", "--dtypes", "float64"], "float64"),
        (["estimate-memory", "m", "--library_name", "diffusers"], "diffusers"),
    ):
        with pytest.raises(SystemExit) as excinfo:
            root.parse_args(argv)
        assert excinfo.value.code == 2
        assert named in capsys.readouterr().err


def test_each_call_builds_an_independent_parser():
    one = estimate_command_parser()
    root = argparse.ArgumentParser(prog="accelerate")
    two = estimate_command_parser(root.add_subparsers())
    # Registering the subcommand afterwards does not give the standalone parser a function.
    assert not hasattr(one.parse_args(["m"]), "func")
    assert two.parse_args(["m"]).func == estimate_command
