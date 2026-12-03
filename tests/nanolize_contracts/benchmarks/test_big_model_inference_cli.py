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

"""Tests of the program benchmarks/big_model_inference/big_model_inference.py.

The program is run the way ``python benchmarks/big_model_inference/big_model_inference.py``
runs it: as ``__main__``, with its own directory first on the module search path.  Only
what it does before it loads a model is tested here, so nothing is downloaded.
"""

import pathlib
import runpy
import sys

import pytest


PROGRAM = pathlib.Path(__file__).resolve().parents[3] / "benchmarks" / "big_model_inference" / "big_model_inference.py"
IS_CAUSAL_MESSAGE = "Could not infer the default for `--is_causal`, pass either True or False for it."


def run_program(*arguments):
    directory = str(PROGRAM.parent)
    saved_argv = sys.argv
    known = set(sys.modules)
    sys.argv = [str(PROGRAM), *arguments]
    sys.path.insert(0, directory)
    try:
        runpy.run_path(str(PROGRAM), run_name="__main__")
    finally:
        sys.argv = saved_argv
        sys.path.remove(directory)
        # The helper modules that lie beside the program are loaded anew by the next run.
        for name in sorted(set(sys.modules) - known):
            location = getattr(sys.modules[name], "__file__", None)
            if location and pathlib.Path(location).parent == PROGRAM.parent:
                sys.modules.pop(name)


def test_help_describes_the_program_and_its_options(capsys):
    with pytest.raises(SystemExit) as caught:
        run_program("--help")

    assert caught.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "Run and time generations on a big model using Accelerate." in text
    assert "model_name" in text
    for option in ("--tokenizer_name", "--is_causal", "--model_revision", "--torch_dtype", "--disk_offload"):
        assert option in text
    assert "Whether or not the model is causal." in text
    assert "The revision to use for the model checkpoint." in text
    assert "The dtype for the model." in text


def test_model_name_is_required(capsys):
    with pytest.raises(SystemExit) as caught:
        run_program()

    assert caught.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error: the following arguments are required: model_name" in captured.err


@pytest.mark.parametrize(
    "arguments, message",
    [
        (["some/model", "--no_such_option"], "error: unrecognized arguments: --no_such_option"),
        (["some/model", "--is_causal"], "error: argument --is_causal: expected one argument"),
        (["some/model", "--tokenizer_name"], "error: argument --tokenizer_name: expected one argument"),
        (["some/model", "--model_revision"], "error: argument --model_revision: expected one argument"),
        (["some/model", "--torch_dtype"], "error: argument --torch_dtype: expected one argument"),
        # --disk_offload is a flag and takes no value.
        (["some/model", "--disk_offload", "yes"], "error: unrecognized arguments: yes"),
    ],
)
def test_bad_command_lines_exit_with_status_two(capsys, arguments, message):
    with pytest.raises(SystemExit) as caught:
        run_program(*arguments)

    assert caught.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert message in captured.err


@pytest.mark.parametrize(
    "arguments",
    [
        ["some/unknown-model"],
        # The names of the known models are matched as they are written.
        ["t0pp"],
        ["GPT-J-6B"],
        ["some/unknown-model", "--tokenizer_name", "some/tokenizer"],
        ["some/unknown-model", "--model_revision", "main"],
        ["some/unknown-model", "--torch_dtype", "float16"],
        ["some/unknown-model", "--disk_offload"],
        ["some/unknown-model", "--torch_dtype", "no_such_dtype", "--disk_offload"],
    ],
)
def test_unknown_model_needs_is_causal(capsys, arguments):
    with pytest.raises(ValueError) as caught:
        run_program(*arguments)

    assert str(caught.value) == IS_CAUSAL_MESSAGE
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("model_name", ["gpt-j-6b", "gpt-neox", "opt", "T0pp"])
def test_known_model_has_a_default_for_is_causal(capsys, model_name):
    # A dtype that torch does not have stops the program before it loads anything,
    # and shows that the command line itself was accepted without --is_causal.
    with pytest.raises(AttributeError, match="no_such_dtype"):
        run_program(model_name, "--torch_dtype", "no_such_dtype")

    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "arguments",
    [
        ["some/unknown-model", "--is_causal", "True"],
        ["some/unknown-model", "--is_causal", "True", "--tokenizer_name", "some/tokenizer"],
        ["some/unknown-model", "--is_causal", "True", "--model_revision", "sharded", "--disk_offload"],
        ["T0pp", "--is_causal", "True"],
    ],
)
def test_torch_dtype_is_looked_up_in_torch(capsys, arguments):
    with pytest.raises(AttributeError, match="no_such_dtype"):
        run_program(*arguments, "--torch_dtype", "no_such_dtype")

    assert capsys.readouterr().out == ""


def test_runs_are_independent_of_each_other(capsys):
    # A run for a known model leaves no default behind for the next, unknown one.
    with pytest.raises(AttributeError, match="no_such_dtype"):
        run_program("opt", "--torch_dtype", "no_such_dtype")
    with pytest.raises(ValueError) as caught:
        run_program("some/unknown-model", "--torch_dtype", "no_such_dtype")
    assert str(caught.value) == IS_CAUSAL_MESSAGE
    with pytest.raises(AttributeError, match="no_such_dtype"):
        run_program("opt", "--torch_dtype", "no_such_dtype")
    assert capsys.readouterr().out == ""
