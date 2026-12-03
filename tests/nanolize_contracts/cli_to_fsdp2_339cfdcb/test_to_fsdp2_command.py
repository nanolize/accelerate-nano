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

import argparse
import logging

import pytest
import yaml

from accelerate.commands.to_fsdp2 import to_fsdp2_command, to_fsdp2_command_parser


FSDP1_CONFIG = {
    "compute_environment": "LOCAL_MACHINE",
    "distributed_type": "FSDP",
    "fsdp_config": {
        "fsdp_auto_wrap_policy": "TRANSFORMER_BASED_WRAP",
        "fsdp_backward_prefetch": "BACKWARD_PRE",
        "fsdp_forward_prefetch": False,
        "fsdp_offload_params": False,
        "fsdp_sharding_strategy": "SHARD_GRAD_OP",
        "fsdp_use_orig_params": True,
    },
    "num_processes": 2,
}

FSDP2_CONFIG = {
    "compute_environment": "LOCAL_MACHINE",
    "distributed_type": "FSDP",
    "fsdp_config": {
        "fsdp_auto_wrap_policy": "TRANSFORMER_BASED_WRAP",
        "fsdp_offload_params": False,
        "fsdp_reshard_after_forward": False,
        "fsdp_version": 2,
    },
    "num_processes": 2,
}


def write_yaml(path, data):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f)
    return path


def read_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def parse_args(*argv):
    return to_fsdp2_command_parser().parse_args([str(arg) for arg in argv])


def test_standalone_parser_defaults():
    parser = to_fsdp2_command_parser()

    assert isinstance(parser, argparse.ArgumentParser)
    assert parser.description == "Convert an Accelerate config from FSDP1 to FSDP2"

    args = parser.parse_args(["--config_file", "config.yaml"])
    assert args.config_file == "config.yaml"
    assert args.overwrite is False
    assert args.output_file is None
    assert not hasattr(args, "func")


def test_standalone_parser_all_options():
    args = parse_args("--config_file", "config.yaml", "--overwrite", "--output_file", "new.yaml")

    assert args.config_file == "config.yaml"
    assert args.overwrite is True
    assert args.output_file == "new.yaml"


def test_standalone_parser_accepts_dashes_in_option_names():
    args = to_fsdp2_command_parser().parse_args(["--config-file", "config.yaml", "--output-file", "new.yaml"])

    assert args.config_file == "config.yaml"
    assert args.output_file == "new.yaml"
    assert args.overwrite is False


def test_parser_requires_config_file(capsys):
    parser = to_fsdp2_command_parser()

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--output_file", "new.yaml"])

    assert exc_info.value.code == 2
    assert "--config_file" in capsys.readouterr().err


def test_parser_help_names_the_three_options():
    text = to_fsdp2_command_parser().format_help()

    assert "Convert an Accelerate config from FSDP1 to FSDP2" in text
    for option in ("--config_file", "--overwrite", "--output_file"):
        assert option in text


def test_subparser_registers_to_fsdp2_subcommand(tmp_path):
    config_file = write_yaml(tmp_path / "config.yaml", FSDP1_CONFIG)
    output_file = tmp_path / "new.yaml"
    root = argparse.ArgumentParser(prog="accelerate")
    subparsers = root.add_subparsers()

    sub = to_fsdp2_command_parser(subparsers=subparsers)
    assert isinstance(sub, argparse.ArgumentParser)
    assert sub.description == "Convert an Accelerate config from FSDP1 to FSDP2"

    args = root.parse_args(["to-fsdp2", "--config_file", str(config_file), "--output_file", str(output_file)])
    assert args.config_file == str(config_file)
    assert args.output_file == str(output_file)
    assert args.overwrite is False
    assert args.func == to_fsdp2_command

    args.func(args)
    assert read_yaml(output_file) == FSDP2_CONFIG


def test_subparser_requires_config_file(capsys):
    root = argparse.ArgumentParser(prog="accelerate")
    to_fsdp2_command_parser(subparsers=root.add_subparsers())

    with pytest.raises(SystemExit) as exc_info:
        root.parse_args(["to-fsdp2", "--overwrite"])

    assert exc_info.value.code == 2
    assert "--config_file" in capsys.readouterr().err


def test_command_writes_converted_config_to_output_file(tmp_path):
    config_file = write_yaml(tmp_path / "config.yaml", FSDP1_CONFIG)
    output_file = tmp_path / "new.yaml"
    args = parse_args("--config_file", config_file, "--output_file", output_file)

    to_fsdp2_command(args)

    assert read_yaml(output_file) == FSDP2_CONFIG
    assert read_yaml(config_file) == FSDP1_CONFIG


def test_output_file_is_block_style_yaml_with_sorted_keys(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "num_processes: 2\n"
        "fsdp_config:\n"
        "  fsdp_sharding_strategy: FULL_SHARD\n"
        "  fsdp_offload_params: false\n"
        "  fsdp_backward_prefetch: BACKWARD_PRE\n"
        "distributed_type: FSDP\n",
        encoding="utf-8",
    )
    output_file = tmp_path / "new.yaml"
    args = parse_args("--config_file", config_file, "--output_file", output_file)

    to_fsdp2_command(args)

    assert output_file.read_bytes().decode("utf-8").splitlines() == [
        "distributed_type: FSDP",
        "fsdp_config:",
        "  fsdp_offload_params: false",
        "  fsdp_reshard_after_forward: true",
        "  fsdp_version: 2",
        "num_processes: 2",
    ]


def test_overwrite_rewrites_the_config_file_in_place(tmp_path):
    config_file = write_yaml(tmp_path / "config.yaml", FSDP1_CONFIG)
    args = to_fsdp2_command_parser().parse_args(["--config_file", str(config_file), "--overwrite"])

    to_fsdp2_command(args)

    assert read_yaml(config_file) == FSDP2_CONFIG
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.yaml"]


def test_overwrite_run_twice_keeps_the_converted_file_and_warns(tmp_path, caplog):
    config_file = write_yaml(tmp_path / "config.yaml", FSDP1_CONFIG)
    parser = to_fsdp2_command_parser()

    to_fsdp2_command(parser.parse_args(["--config_file", str(config_file), "--overwrite"]))
    assert read_yaml(config_file) == FSDP2_CONFIG
    caplog.clear()

    with caplog.at_level(logging.WARNING):
        to_fsdp2_command(parser.parse_args(["--config_file", str(config_file), "--overwrite"]))

    assert read_yaml(config_file) == FSDP2_CONFIG
    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert warnings == [
        "Config already specifies FSDP2, skipping conversion...",
        "If the config doesn't use new argument names, change `fsdp_version` to `1` and rerun the command.",
    ]


def test_overwrite_with_existing_output_file_replaces_the_output_only(tmp_path):
    config_file = write_yaml(tmp_path / "config.yaml", FSDP1_CONFIG)
    output_file = write_yaml(tmp_path / "new.yaml", {"stale": True})
    args = parse_args("--config_file", config_file, "--output_file", output_file, "--overwrite")

    to_fsdp2_command(args)

    assert read_yaml(output_file) == FSDP2_CONFIG
    assert read_yaml(config_file) == FSDP1_CONFIG


def test_existing_output_file_without_overwrite_is_refused(tmp_path):
    config_file = write_yaml(tmp_path / "config.yaml", FSDP1_CONFIG)
    output_file = write_yaml(tmp_path / "new.yaml", {"stale": True})
    args = parse_args("--config_file", config_file, "--output_file", output_file)

    with pytest.raises(FileExistsError) as exc_info:
        to_fsdp2_command(args)

    assert str(exc_info.value) == f"Output file {output_file} already exists and --overwrite is not set"
    assert read_yaml(output_file) == {"stale": True}
    assert read_yaml(config_file) == FSDP1_CONFIG


def test_missing_output_file_without_overwrite_is_refused(tmp_path):
    config_file = write_yaml(tmp_path / "config.yaml", FSDP1_CONFIG)
    args = to_fsdp2_command_parser().parse_args(["--config_file", str(config_file)])

    with pytest.raises(ValueError) as exc_info:
        to_fsdp2_command(args)

    assert str(exc_info.value) == "If --overwrite is not set, --output_file must be provided"
    assert read_yaml(config_file) == FSDP1_CONFIG
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.yaml"]


def test_nonexistent_config_file_is_refused(tmp_path):
    config_file = tmp_path / "nonexistent.yaml"
    output_file = tmp_path / "new.yaml"
    args = parse_args("--config_file", config_file, "--output_file", output_file)

    with pytest.raises(FileNotFoundError) as exc_info:
        to_fsdp2_command(args)

    assert str(exc_info.value) == f"Config file {config_file} not found"
    assert not output_file.exists()


def test_nonexistent_config_file_is_reported_before_missing_output_file(tmp_path):
    config_file = tmp_path / "nonexistent.yaml"
    args = to_fsdp2_command_parser().parse_args(["--config_file", str(config_file)])

    with pytest.raises(FileNotFoundError) as exc_info:
        to_fsdp2_command(args)

    assert str(exc_info.value) == f"Config file {config_file} not found"


def test_empty_config_file_is_refused_and_no_output_is_written(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("", encoding="utf-8")
    output_file = tmp_path / "new.yaml"
    args = parse_args("--config_file", config_file, "--output_file", output_file)

    with pytest.raises(ValueError) as exc_info:
        to_fsdp2_command(args)

    assert str(exc_info.value) == "Config file is empty"
    assert not output_file.exists()


def test_config_without_fsdp_section_is_copied_unchanged(tmp_path):
    config = {"compute_environment": "LOCAL_MACHINE", "distributed_type": "MULTI_GPU", "num_processes": 2}
    config_file = write_yaml(tmp_path / "config.yaml", config)
    output_file = tmp_path / "new.yaml"
    args = parse_args("--config_file", config_file, "--output_file", output_file)

    to_fsdp2_command(args)

    assert read_yaml(output_file) == config
