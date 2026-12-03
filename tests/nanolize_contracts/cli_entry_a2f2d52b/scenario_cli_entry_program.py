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

import os
import runpy
import sys
from pathlib import Path


PROGRAM = Path(__file__).resolve().parents[3] / "src" / "accelerate" / "commands" / "accelerate_cli.py"


def run_cli(*args, cwd=None):
    """Runs the accelerate program with `args`, 80 columns wide, from the directory `cwd` when one is given."""
    saved_argv = sys.argv
    saved_columns = os.environ.get("COLUMNS")
    saved_cwd = os.getcwd()
    sys.argv = ["accelerate", *args]
    os.environ["COLUMNS"] = "80"
    if cwd is not None:
        os.chdir(cwd)
    try:
        runpy.run_path(str(PROGRAM), run_name="__main__")
    finally:
        os.chdir(saved_cwd)
        if saved_columns is None:
            os.environ.pop("COLUMNS", None)
        else:
            os.environ["COLUMNS"] = saved_columns
        sys.argv = saved_argv


def scenario_no_arguments():
    run_cli()


def scenario_help_flag():
    run_cli("--help")


def scenario_unknown_subcommand():
    run_cli("bogus")


def scenario_unknown_option_without_subcommand():
    run_cli("--bogus")


def scenario_unknown_option_after_env_subcommand():
    run_cli("env", "--bogus")


def scenario_config_unknown_subcommand():
    run_cli("config", "bogus")


def scenario_config_help():
    run_cli("config", "--help")


def scenario_config_default_help():
    run_cli("config", "default", "--help")


def scenario_config_update_help():
    run_cli("config", "update", "--help")


def scenario_env_help():
    run_cli("env", "--help")


def scenario_test_help():
    run_cli("test", "--help")


def scenario_to_fsdp2_help():
    run_cli("to-fsdp2", "--help")


def scenario_merge_weights_help():
    run_cli("merge-weights", "--help")


def scenario_tpu_config_help():
    run_cli("tpu-config", "--help")


def scenario_estimate_memory_help():
    run_cli("estimate-memory", "--help")


def scenario_to_fsdp2_without_arguments():
    run_cli("to-fsdp2")


def scenario_merge_weights_without_arguments():
    run_cli("merge-weights")


def scenario_merge_weights_one_argument():
    run_cli("merge-weights", "checkpoints")


def scenario_estimate_memory_without_arguments():
    run_cli("estimate-memory")


def scenario_estimate_memory_unknown_library_name():
    run_cli("estimate-memory", "some-model", "--library_name", "bogus")


def scenario_config_default_unknown_mixed_precision(tmp_path):
    run_cli("config", "default", "--config_file", "config.yaml", "--mixed_precision", "fp4", cwd=tmp_path)


def scenario_config_default_called_twice(tmp_path):
    run_cli("config", "default", "--config_file", "config.yaml", "--mixed-precision", "bf16", cwd=tmp_path)
    run_cli("config", "default", "--config_file", "config.yaml", cwd=tmp_path)
    return sorted(path.name for path in tmp_path.iterdir())


def scenario_config_update_missing_file(tmp_path):
    run_cli("config", "update", "--config_file", "missing.yaml", cwd=tmp_path)


def scenario_config_update_after_default(tmp_path):
    run_cli("config", "default", "--config_file", "config.yaml", "--mixed_precision", "fp16", cwd=tmp_path)
    run_cli("config", "update", "--config-file", "config.yaml", cwd=tmp_path)
    lines = (tmp_path / "config.yaml").read_text(encoding="utf-8").splitlines()
    return [line for line in lines if line.startswith(("compute_environment", "mixed_precision", "debug"))]


def scenario_to_fsdp2_full_shard_to_output_file(tmp_path):
    (tmp_path / "fsdp1.yaml").write_text(
        "fsdp_config:\n  fsdp_min_num_params: 5\n  fsdp_sharding_strategy: FULL_SHARD\nmixed_precision: fp16\n",
        encoding="utf-8",
    )
    run_cli("to-fsdp2", "--config_file", "fsdp1.yaml", "--output_file", "fsdp2.yaml", cwd=tmp_path)
    return (tmp_path / "fsdp2.yaml").read_text(encoding="utf-8")


def scenario_to_fsdp2_overwrite_in_place(tmp_path):
    (tmp_path / "fsdp1.yaml").write_text(
        "fsdp_config:\n  fsdp_sharding_strategy: NO_SHARD\n  fsdp_state_dict_type: SHARDED_STATE_DICT\n",
        encoding="utf-8",
    )
    run_cli("to-fsdp2", "--config-file", "fsdp1.yaml", "--overwrite", cwd=tmp_path)
    return (tmp_path / "fsdp1.yaml").read_text(encoding="utf-8")


def scenario_to_fsdp2_without_output_file_or_overwrite(tmp_path):
    (tmp_path / "fsdp1.yaml").write_text("fsdp_config:\n  fsdp_min_num_params: 5\n", encoding="utf-8")
    run_cli("to-fsdp2", "--config_file", "fsdp1.yaml", cwd=tmp_path)


def scenario_to_fsdp2_missing_config_file(tmp_path):
    run_cli("to-fsdp2", "--config_file", "missing.yaml", "--overwrite", cwd=tmp_path)


def scenario_to_fsdp2_existing_output_file(tmp_path):
    (tmp_path / "fsdp1.yaml").write_text("fsdp_config:\n  fsdp_min_num_params: 5\n", encoding="utf-8")
    (tmp_path / "fsdp2.yaml").write_text("kept: true\n", encoding="utf-8")
    try:
        run_cli("to-fsdp2", "--config_file", "fsdp1.yaml", "--output_file", "fsdp2.yaml", cwd=tmp_path)
    finally:
        print((tmp_path / "fsdp2.yaml").read_text(encoding="utf-8"))


def scenario_to_fsdp2_empty_config_file(tmp_path):
    (tmp_path / "empty.yaml").write_text("", encoding="utf-8")
    run_cli("to-fsdp2", "--config_file", "empty.yaml", "--overwrite", cwd=tmp_path)


def scenario_tpu_config_debug_single_command(tmp_path):
    run_cli("config", "default", "--config_file", "config.yaml", cwd=tmp_path)
    run_cli(
        "tpu-config",
        "--config_file",
        "config.yaml",
        "--debug",
        "--command",
        "echo hi",
        "--tpu_name",
        "pod",
        "--tpu_zone",
        "zone-a",
        cwd=tmp_path,
    )


def scenario_tpu_config_debug_alpha_dev_install(tmp_path):
    run_cli("config", "default", "--config_file", "config.yaml", cwd=tmp_path)
    run_cli(
        "tpu-config",
        "--config-file",
        "config.yaml",
        "--debug",
        "--use-alpha",
        "--install-accelerate",
        "--accelerate-version",
        "dev",
        "--command",
        "echo",
        "one",
        "--command",
        "echo two",
        "--tpu-name",
        "pod",
        "--tpu-zone",
        "zone-a",
        cwd=tmp_path,
    )


def scenario_tpu_config_debug_command_file(tmp_path):
    run_cli("config", "default", "--config_file", "config.yaml", cwd=tmp_path)
    (tmp_path / "commands.txt").write_text("echo one\necho two\n", encoding="utf-8")
    run_cli(
        "tpu-config",
        "--config_file",
        "config.yaml",
        "--debug",
        "--install_accelerate",
        "--command_file",
        "commands.txt",
        "--tpu_name",
        "pod",
        "--tpu_zone",
        "zone-a",
        cwd=tmp_path,
    )


def scenario_tpu_config_debug_without_command(tmp_path):
    run_cli("config", "default", "--config_file", "config.yaml", cwd=tmp_path)
    run_cli("tpu-config", "--config_file", "config.yaml", "--debug", cwd=tmp_path)


def scenario_env_missing_config_file(tmp_path):
    run_cli("env", "--config_file", "missing.yaml", cwd=tmp_path)
