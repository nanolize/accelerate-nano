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
import json
import runpy
import sys
import warnings

import pytest
import yaml

from accelerate.commands.config.config_args import ClusterConfig, load_config_from_file
from accelerate.utils import write_basic_config


CONFIG_PACKAGE_PROGRAM = "accelerate.commands.config.__init__"
CONFIG_PROGRAM = "accelerate.commands.config.config"


def run_program(module, arguments):
    """Runs a program of the project as `__main__` with `arguments` and returns its exit code (None without one)."""
    previous = sys.argv
    sys.argv = [module] + [str(argument) for argument in arguments]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            runpy.run_module(module, run_name="__main__")
    except SystemExit as stop:
        return stop.code
    finally:
        sys.argv = previous
    return None


def read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def write_text(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


# --- accelerate.utils.write_basic_config ------------------------------------------------------------------------


def test_write_basic_config_writes_a_cluster_config(tmp_path, capsys):
    location = tmp_path / "nested" / "folder" / "config.json"
    result = write_basic_config(mixed_precision="fp16", save_location=str(location))
    assert result == location
    assert location.is_file()
    assert capsys.readouterr().out == ""

    content = json.loads(read_text(location))
    assert content["compute_environment"] == "LOCAL_MACHINE"
    assert content["mixed_precision"] == "fp16"
    assert content["debug"] is False
    assert content["enable_cpu_affinity"] is False
    assert isinstance(content["use_cpu"], bool)
    assert isinstance(content["num_processes"], int)
    assert content["num_processes"] >= 1
    # One process is not distributed, several are.
    assert (content["distributed_type"] == "NO") == (content["num_processes"] == 1)

    loaded = load_config_from_file(str(location))
    assert isinstance(loaded, ClusterConfig)
    assert loaded.mixed_precision == "fp16"
    assert loaded.num_processes == content["num_processes"]


def test_write_basic_config_defaults_to_no_mixed_precision(tmp_path):
    location = tmp_path / "config.json"
    assert write_basic_config(save_location=str(location)) == location
    assert json.loads(read_text(location))["mixed_precision"] == "no"


@pytest.mark.parametrize("given, written", [("FP16", "fp16"), ("bf16", "bf16"), ("Fp8", "fp8"), ("NO", "no")])
def test_write_basic_config_lowers_mixed_precision(tmp_path, given, written):
    location = tmp_path / "config.json"
    assert write_basic_config(mixed_precision=given, save_location=str(location)) == location
    assert json.loads(read_text(location))["mixed_precision"] == written


def test_write_basic_config_does_not_override_an_existing_file(tmp_path, capsys):
    location = tmp_path / "config.json"
    assert write_basic_config(mixed_precision="bf16", save_location=str(location)) == location
    first = read_text(location)
    capsys.readouterr()

    assert write_basic_config(mixed_precision="fp16", save_location=str(location)) is False
    assert capsys.readouterr().out == (
        f"Configuration already exists at {location}, will not override. "
        "Run `accelerate config` manually or pass a different `save_location`.\n"
    )
    assert read_text(location) == first
    assert json.loads(first)["mixed_precision"] == "bf16"


def test_write_basic_config_rejects_unknown_mixed_precision(tmp_path):
    location = tmp_path / "config.json"
    with pytest.raises(ValueError) as error:
        write_basic_config(mixed_precision="INT8", save_location=str(location))
    assert str(error.value) == "`mixed_precision` should be one of 'no', 'fp16', 'bf16', or 'fp8'. Received int8"
    assert not location.exists()


def test_write_basic_config_file_with_yaml_name_is_loadable(tmp_path):
    location = tmp_path / "config.yaml"
    assert write_basic_config(mixed_precision="bf16", save_location=str(location)) == location
    assert yaml.safe_load(read_text(location))["mixed_precision"] == "bf16"
    loaded = load_config_from_file(str(location))
    assert isinstance(loaded, ClusterConfig)
    assert loaded.mixed_precision == "bf16"
    assert loaded.compute_environment == "LOCAL_MACHINE"


# --- src/accelerate/commands/config/__init__.py -----------------------------------------------------------------


def test_config_package_program_without_subcommand_prints_help_and_exits_1(capsys):
    assert run_program(CONFIG_PACKAGE_PROGRAM, []) == 1
    captured = capsys.readouterr()
    assert "--config_file" in captured.out
    assert "default" in captured.out
    assert "update" in captured.out
    assert captured.err == ""


def test_config_package_program_help_exits_0(capsys):
    assert run_program(CONFIG_PACKAGE_PROGRAM, ["--help"]) == 0
    captured = capsys.readouterr()
    assert "--config_file" in captured.out
    assert "{default,update}" in captured.out


def test_config_package_program_rejects_unknown_subcommand(capsys):
    assert run_program(CONFIG_PACKAGE_PROGRAM, ["remove"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "remove" in captured.err


def test_default_subcommand_writes_config_and_reports_it(tmp_path, capsys):
    location = tmp_path / "sub" / "default.json"
    code = run_program(CONFIG_PACKAGE_PROGRAM, ["default", "--config_file", location, "--mixed_precision", "bf16"])
    assert code is None
    assert capsys.readouterr().out == f"accelerate configuration saved at {location}\n"
    content = json.loads(read_text(location))
    assert content["mixed_precision"] == "bf16"
    assert content["compute_environment"] == "LOCAL_MACHINE"
    assert content["debug"] is False


def test_default_subcommand_twice_keeps_the_first_file(tmp_path, capsys):
    location = tmp_path / "default.json"
    arguments = ["default", "--config_file", location, "--mixed_precision", "fp16"]
    assert run_program(CONFIG_PACKAGE_PROGRAM, arguments) is None
    first = read_text(location)
    capsys.readouterr()

    assert run_program(CONFIG_PACKAGE_PROGRAM, ["default", "--config_file", location]) is None
    assert capsys.readouterr().out == (
        f"Configuration already exists at {location}, will not override. "
        "Run `accelerate config` manually or pass a different `save_location`.\n"
    )
    assert read_text(location) == first
    assert json.loads(first)["mixed_precision"] == "fp16"


def test_default_subcommand_without_mixed_precision_writes_no(tmp_path, capsys):
    location = tmp_path / "default.json"
    assert run_program(CONFIG_PACKAGE_PROGRAM, ["default", "--config_file", location]) is None
    assert capsys.readouterr().out == f"accelerate configuration saved at {location}\n"
    assert json.loads(read_text(location))["mixed_precision"] == "no"


def test_default_subcommand_rejects_mixed_precision_outside_its_choices(tmp_path, capsys):
    location = tmp_path / "default.json"
    code = run_program(CONFIG_PACKAGE_PROGRAM, ["default", "--config_file", location, "--mixed_precision", "fp8"])
    assert code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--mixed_precision" in captured.err
    assert not location.exists()


def test_update_subcommand_adds_latest_defaults_to_yaml_file(tmp_path, capsys):
    location = tmp_path / "old.yaml"
    write_text(
        location,
        "compute_environment: LOCAL_MACHINE\ndistributed_type: MULTI_GPU\nfp16: true\nnum_processes: 2\n"
        "main_process_port: 29500\nuse_cpu: false\n",
    )
    assert run_program(CONFIG_PACKAGE_PROGRAM, ["update", "--config_file", location]) is None
    assert capsys.readouterr().out == f"Successfully updated the configuration file at {location}.\n"
    assert yaml.safe_load(read_text(location)) == {
        "compute_environment": "LOCAL_MACHINE",
        "debug": False,
        "distributed_type": "MULTI_GPU",
        "downcast_bf16": False,
        "enable_cpu_affinity": False,
        "machine_rank": 0,
        "main_process_port": 29500,
        "main_training_function": "main",
        "mixed_precision": "fp16",
        "num_machines": 1,
        "num_processes": 2,
        "rdzv_backend": "static",
        "same_network": False,
        "tpu_use_cluster": False,
        "tpu_use_sudo": False,
        "use_cpu": False,
    }
    # The file is YAML now, not JSON.
    with pytest.raises(json.JSONDecodeError):
        json.loads(read_text(location))


def test_update_subcommand_keeps_json_file_as_json_and_repeats(tmp_path, capsys):
    location = tmp_path / "old.json"
    write_text(location, json.dumps({"distributed_type": "NO", "dynamo_backend": "INDUCTOR", "mixed_precision": "no"}))
    assert run_program(CONFIG_PACKAGE_PROGRAM, ["update", "--config_file", location]) is None
    assert capsys.readouterr().out == f"Successfully updated the configuration file at {location}.\n"
    expected = {
        "compute_environment": "LOCAL_MACHINE",
        "debug": False,
        "distributed_type": "NO",
        "downcast_bf16": False,
        "dynamo_config": {"dynamo_backend": "INDUCTOR"},
        "enable_cpu_affinity": False,
        "machine_rank": 0,
        "main_training_function": "main",
        "mixed_precision": "no",
        "num_machines": 1,
        "num_processes": 1,
        "rdzv_backend": "static",
        "same_network": False,
        "tpu_use_cluster": False,
        "tpu_use_sudo": False,
        "use_cpu": False,
    }
    first = read_text(location)
    assert json.loads(first) == expected

    # Updating an up to date file leaves it as it is.
    assert run_program(CONFIG_PACKAGE_PROGRAM, ["update", "--config_file", location]) is None
    assert capsys.readouterr().out == f"Successfully updated the configuration file at {location}.\n"
    assert read_text(location) == first


def test_update_subcommand_refuses_a_missing_file(tmp_path, capsys):
    location = tmp_path / "missing.yaml"
    with pytest.raises(ValueError) as error:
        run_program(CONFIG_PACKAGE_PROGRAM, ["update", "--config_file", location])
    assert str(error.value) == f"The passed config file located at {location} doesn't exist."
    assert not location.exists()
    assert "Successfully updated" not in capsys.readouterr().out


def test_update_subcommand_leaves_a_file_with_unknown_keys_alone(tmp_path, capsys):
    location = tmp_path / "bad.yaml"
    text = "distributed_type: 'NO'\nnot_an_option: 1\n"
    write_text(location, text)
    with pytest.raises(ValueError) as error:
        run_program(CONFIG_PACKAGE_PROGRAM, ["update", "--config_file", location])
    assert str(error.value) == (
        f"The config file at {location} had unknown keys (['not_an_option']), please try upgrading your `accelerate`"
        " version or fix (and potentially remove) these keys from your config file."
    )
    assert read_text(location) == text
    assert "Successfully updated" not in capsys.readouterr().out


# --- src/accelerate/commands/config/config.py -------------------------------------------------------------------


def test_config_program_help_names_config_file_option(capsys):
    assert run_program(CONFIG_PROGRAM, ["--help"]) == 0
    captured = capsys.readouterr()
    assert "--config_file" in captured.out
    # The stand-alone program has no subcommands.
    assert "{default,update}" not in captured.out
    assert captured.err == ""


def test_config_program_rejects_unknown_option(capsys):
    assert run_program(CONFIG_PROGRAM, ["--save_to", "somewhere.yaml"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--save_to" in captured.err


def test_config_program_config_file_needs_a_value(capsys):
    assert run_program(CONFIG_PROGRAM, ["--config_file"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--config_file" in captured.err
