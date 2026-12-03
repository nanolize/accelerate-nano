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
import os
import runpy
import sys

import pytest
import yaml


CONFIG_PACKAGE_PROGRAM = "accelerate.commands.config.__init__"


@pytest.fixture(scope="module")
def hf_home(tmp_path_factory):
    # The default location follows the environment the project is first imported in, so `HF_HOME` is set before
    # anything of the project is imported; nothing is written when the project was imported already.
    if "accelerate" in sys.modules:
        pytest.skip("accelerate was imported before HF_HOME could be set")
    home = tmp_path_factory.mktemp("hf_home")
    previous = os.environ.get("HF_HOME")
    os.environ["HF_HOME"] = str(home)
    try:
        yield home
    finally:
        if previous is None:
            os.environ.pop("HF_HOME", None)
        else:
            os.environ["HF_HOME"] = previous


def run_program(arguments):
    previous = sys.argv
    sys.argv = [CONFIG_PACKAGE_PROGRAM] + list(arguments)
    try:
        runpy.run_module(CONFIG_PACKAGE_PROGRAM, run_name="__main__")
    except SystemExit as stop:
        return stop.code
    finally:
        sys.argv = previous
    return None


def read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def test_default_config_file_lives_under_hf_home(hf_home, capsys):
    expected = os.path.join(str(hf_home), "accelerate", "default_config.yaml")
    assert not os.path.exists(expected)

    # `accelerate config default` without `--config_file` writes the default file.
    assert run_program(["default", "--mixed_precision", "bf16"]) is None
    assert capsys.readouterr().out == f"accelerate configuration saved at {expected}\n"
    assert os.path.isfile(expected)
    assert sorted(os.listdir(os.path.join(str(hf_home), "accelerate"))) == ["default_config.yaml"]
    assert yaml.safe_load(read_text(expected))["mixed_precision"] == "bf16"

    from accelerate.commands.config.config_args import ClusterConfig, load_config_from_file
    from accelerate.utils import write_basic_config

    # Without a file name the default file is the one that is read.
    loaded = load_config_from_file(None)
    assert isinstance(loaded, ClusterConfig)
    assert loaded.mixed_precision == "bf16"
    assert loaded.compute_environment == "LOCAL_MACHINE"
    assert ClusterConfig.from_yaml_file() == loaded

    # It is also where `write_basic_config` saves by default, and it does not override the file.
    assert write_basic_config(mixed_precision="fp16") is False
    assert capsys.readouterr().out == (
        f"Configuration already exists at {expected}, will not override. "
        "Run `accelerate config` manually or pass a different `save_location`.\n"
    )

    # `accelerate config update` without `--config_file` updates the default file in place.
    assert run_program(["update"]) is None
    assert capsys.readouterr().out == f"Successfully updated the configuration file at {expected}.\n"
    updated = yaml.safe_load(read_text(expected))
    assert updated["mixed_precision"] == "bf16"
    assert updated["compute_environment"] == "LOCAL_MACHINE"
    assert load_config_from_file(None).mixed_precision == "bf16"
