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

import json
import re
import runpy
import sys
from pathlib import Path

import pytest
import yaml

import accelerate


PROGRAM = Path(__file__).resolve().parents[3] / "src" / "accelerate" / "commands" / "accelerate_cli.py"

SUBCOMMANDS = ["config", "env", "estimate-memory", "launch", "merge-weights", "test", "to-fsdp2", "tpu-config"]

TOP_USAGE = "usage: accelerate <command> [<args>]"


@pytest.fixture(autouse=True)
def fixed_terminal_width(monkeypatch):
    monkeypatch.setenv("COLUMNS", "80")


def run_cli(capsys, *args):
    """Runs the accelerate program with `args`; returns (exit status, stdout, stderr)."""
    saved = sys.argv
    sys.argv = ["accelerate", *[str(arg) for arg in args]]
    status = 0
    try:
        runpy.run_path(str(PROGRAM), run_name="__main__")
    except SystemExit as exit_request:
        status = 0 if exit_request.code is None else exit_request.code
    finally:
        sys.argv = saved
    captured = capsys.readouterr()
    return status, captured.out, captured.err


def listed_commands(help_text):
    found = re.search(r"\{([^{}]*)\}", help_text)
    assert found is not None
    return sorted(found.group(1).split(","))


def test_no_subcommand_prints_help_and_exits_with_status_1(capsys):
    status, out, err = run_cli(capsys)

    assert status == 1
    assert out.startswith(TOP_USAGE + "\n")
    assert "accelerate command helpers" in out
    assert "-h, --help" in out
    assert listed_commands(out) == SUBCOMMANDS
    assert err == ""


def test_help_flag_prints_the_same_help_and_exits_with_status_0(capsys):
    no_args_status, no_args_out, _ = run_cli(capsys)
    long_status, long_out, long_err = run_cli(capsys, "--help")
    short_status, short_out, short_err = run_cli(capsys, "-h")

    assert no_args_status == 1
    assert long_status == 0
    assert short_status == 0
    assert long_out.startswith(TOP_USAGE + "\n")
    assert listed_commands(long_out) == SUBCOMMANDS
    assert long_out == no_args_out
    assert short_out == no_args_out
    assert long_err == ""
    assert short_err == ""


def test_unknown_subcommand_is_rejected_with_status_2(capsys):
    status, out, err = run_cli(capsys, "bogus")

    assert status == 2
    assert out == ""
    assert err.startswith(TOP_USAGE + "\n")
    assert "invalid choice: 'bogus'" in err
    for name in SUBCOMMANDS:
        assert name in err


def test_unknown_option_without_subcommand_is_rejected_with_status_2(capsys):
    status, out, err = run_cli(capsys, "--bogus")

    assert status == 2
    assert out == ""
    assert err.startswith(TOP_USAGE + "\n")
    assert "unrecognized arguments: --bogus" in err


@pytest.mark.parametrize(
    "name,expected",
    [
        ("config", "{default,update}"),
        ("env", "--config_file"),
        ("estimate-memory", "model_name"),
        ("launch", "training_script"),
        ("merge-weights", "checkpoint_directory"),
        ("test", "--config_file"),
        ("to-fsdp2", "--output_file"),
        ("tpu-config", "--tpu_name"),
    ],
)
def test_each_subcommand_has_its_own_help(capsys, name, expected):
    status, out, err = run_cli(capsys, name, "--help")

    assert status == 0
    assert out.startswith(f"{TOP_USAGE} {name} [-h]")
    assert expected in out
    assert err == ""


@pytest.mark.parametrize(
    "name,expected", [("default", "--mixed_precision {no,fp16,bf16}"), ("update", "--config_file CONFIG_FILE")]
)
def test_config_subcommands_have_their_own_help(capsys, name, expected):
    status, out, err = run_cli(capsys, "config", name, "--help")

    assert status == 0
    assert out.startswith("usage: ")
    assert f"config {name} [-h]" in out
    assert expected in out
    assert err == ""


def test_config_help_lists_default_and_update(capsys):
    status, out, _ = run_cli(capsys, "config", "-h")

    assert status == 0
    assert "subcommands:" in out
    assert re.search(r"^    default +Create a default config file", out, flags=re.MULTILINE) is not None
    assert re.search(r"^    update +Update an existing config file", out, flags=re.MULTILINE) is not None


def test_config_rejects_unknown_subcommand(capsys):
    status, out, err = run_cli(capsys, "config", "bogus")

    assert status == 2
    assert out == ""
    assert "invalid choice: 'bogus'" in err
    assert "default" in err
    assert "update" in err


@pytest.mark.parametrize(
    "name,missing",
    [
        ("estimate-memory", "model_name"),
        ("launch", "training_script"),
        ("merge-weights", "checkpoint_directory, output_path"),
        ("to-fsdp2", "--config_file/--config-file"),
    ],
)
def test_subcommand_without_its_required_arguments_exits_with_status_2(capsys, name, missing):
    status, out, err = run_cli(capsys, name)

    assert status == 2
    assert out == ""
    assert err.startswith(f"{TOP_USAGE} {name} [-h]")
    assert f"error: the following arguments are required: {missing}" in err


def test_config_default_then_default_again_then_update(capsys, tmp_path):
    config_file = tmp_path / "nested" / "config.yaml"

    status, out, _ = run_cli(capsys, "config", "default", "--config_file", config_file, "--mixed_precision", "fp16")
    assert status == 0
    assert out == f"accelerate configuration saved at {config_file}\n"
    written = json.loads(config_file.read_text(encoding="utf-8"))
    assert written["compute_environment"] == "LOCAL_MACHINE"
    assert written["mixed_precision"] == "fp16"
    assert written["debug"] is False
    assert written["enable_cpu_affinity"] is False

    # A second call leaves the existing file alone, also when other values are asked for.
    status, out, _ = run_cli(capsys, "config", "default", "--config-file", config_file, "--mixed-precision", "bf16")
    assert status == 0
    assert out == (
        f"Configuration already exists at {config_file}, will not override. "
        "Run `accelerate config` manually or pass a different `save_location`.\n"
    )
    assert json.loads(config_file.read_text(encoding="utf-8")) == written

    status, out, _ = run_cli(capsys, "config", "update", "--config_file", config_file)
    assert status == 0
    assert out == f"Successfully updated the configuration file at {config_file}.\n"
    updated = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    assert updated["compute_environment"] == "LOCAL_MACHINE"
    assert updated["mixed_precision"] == "fp16"
    assert updated["debug"] is False
    assert updated["num_processes"] == written["num_processes"]


def test_config_default_rejects_unknown_mixed_precision(capsys, tmp_path):
    config_file = tmp_path / "config.yaml"

    status, out, err = run_cli(capsys, "config", "default", "--config_file", config_file, "--mixed_precision", "fp4")

    assert status == 2
    assert out == ""
    assert "invalid choice: 'fp4'" in err
    assert not config_file.exists()


def test_config_update_of_missing_file_raises(capsys, tmp_path):
    missing = tmp_path / "missing.yaml"

    with pytest.raises(ValueError, match="doesn't exist") as raised:
        run_cli(capsys, "config", "update", "--config_file", missing)

    assert str(raised.value) == f"The passed config file located at {missing} doesn't exist."


def test_to_fsdp2_converts_a_config_file(capsys, tmp_path):
    source = tmp_path / "fsdp1.yaml"
    target = tmp_path / "fsdp2.yaml"
    source_text = "fsdp_config:\n  fsdp_min_num_params: 5\n  fsdp_sharding_strategy: SHARD_GRAD_OP\nseed: 3\n"
    source.write_text(source_text, encoding="utf-8")

    status, out, _ = run_cli(capsys, "to-fsdp2", "--config_file", source, "--output-file", target)

    assert status == 0
    assert out == ""
    assert yaml.safe_load(target.read_text(encoding="utf-8")) == {
        "fsdp_config": {"fsdp_min_num_params": 5, "fsdp_reshard_after_forward": False, "fsdp_version": 2},
        "seed": 3,
    }
    assert source.read_text(encoding="utf-8") == source_text

    # The output file now exists: the same call is refused, and --overwrite rewrites the input in place.
    with pytest.raises(FileExistsError) as raised:
        run_cli(capsys, "to-fsdp2", "--config_file", source, "--output_file", target)
    assert str(raised.value) == f"Output file {target} already exists and --overwrite is not set"

    status, _, _ = run_cli(capsys, "to-fsdp2", "--config-file", source, "--overwrite")
    assert status == 0
    assert yaml.safe_load(source.read_text(encoding="utf-8")) == {
        "fsdp_config": {"fsdp_min_num_params": 5, "fsdp_reshard_after_forward": False, "fsdp_version": 2},
        "seed": 3,
    }


def test_to_fsdp2_refuses_missing_input_and_missing_output(capsys, tmp_path):
    source = tmp_path / "fsdp1.yaml"

    with pytest.raises(FileNotFoundError) as not_found:
        run_cli(capsys, "to-fsdp2", "--config_file", source, "--overwrite")
    assert str(not_found.value) == f"Config file {source} not found"

    source.write_text("fsdp_config:\n  fsdp_min_num_params: 5\n", encoding="utf-8")
    with pytest.raises(ValueError) as no_output:
        run_cli(capsys, "to-fsdp2", "--config_file", source)
    assert str(no_output.value) == "If --overwrite is not set, --output_file must be provided"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["fsdp1.yaml"]


def test_tpu_config_debug_prints_the_command(capsys, tmp_path):
    config_file = tmp_path / "config.yaml"
    run_cli(capsys, "config", "default", "--config_file", config_file)

    status, out, _ = run_cli(
        capsys,
        "tpu-config",
        "--config_file",
        config_file,
        "--debug",
        "--command",
        "echo hi",
        "--command",
        "ls -l",
        "--tpu_name",
        "pod",
        "--tpu-zone",
        "zone-a",
        "--install_accelerate",
        "--accelerate_version",
        "1.2.3",
    )

    assert status == 0
    assert out == (
        "Running gcloud compute tpus tpu-vm ssh pod --zone zone-a --command "
        "cd /usr/share; pip install accelerate==1.2.3; echo hi; ls -l --worker all\n"
    )


def test_tpu_config_without_a_command_raises(capsys, tmp_path):
    config_file = tmp_path / "config.yaml"
    run_cli(capsys, "config", "default", "--config_file", config_file)

    with pytest.raises(ValueError) as raised:
        run_cli(capsys, "tpu-config", "--config_file", config_file, "--debug")

    assert str(raised.value) == "You must specify either a command file or a command to run on the pod."


def test_env_reports_the_passed_config(capsys, tmp_path):
    config_file = tmp_path / "config.yaml"
    run_cli(capsys, "config", "default", "--config_file", config_file, "--mixed_precision", "bf16")

    status, out, _ = run_cli(capsys, "env", "--config-file", config_file)

    assert status == 0
    lines = out.split("\n")
    assert lines[:4] == [
        "",
        "Copy-and-paste the text below in your GitHub issue",
        "",
        f"- `Accelerate` version: {accelerate.__version__}",
    ]
    assert "- `Accelerate` config passed:" in lines
    assert "- `Accelerate` default config:" not in lines
    passed = lines[lines.index("- `Accelerate` config passed:") + 1 :]
    assert "\t- compute_environment: LOCAL_MACHINE" in passed
    assert "\t- mixed_precision: bf16" in passed
    assert "\t- debug: False" in passed


def test_env_of_missing_config_file_raises(capsys, tmp_path):
    missing = tmp_path / "missing.yaml"

    with pytest.raises(FileNotFoundError) as raised:
        run_cli(capsys, "env", "--config_file", missing)

    assert str(raised.value).startswith(f"The passed configuration file `{missing}` does not exist. ")
