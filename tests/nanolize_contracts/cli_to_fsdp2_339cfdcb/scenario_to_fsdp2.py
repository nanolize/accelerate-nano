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

import contextlib
import io
import logging

import yaml

from accelerate.commands.to_fsdp2 import convert_config_to_fsdp2, to_fsdp2_command, to_fsdp2_command_parser


class ListHandler(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.lines = []

    def emit(self, record):
        self.lines.append(f"{record.levelname}: {record.getMessage()}")


def capture_logs(call):
    root = logging.getLogger()
    handler = ListHandler()
    level = root.level
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    try:
        result = call()
    finally:
        root.setLevel(level)
        root.removeHandler(handler)
    return result, handler.lines


def convert_with_logs(config):
    result, logs = capture_logs(lambda: convert_config_to_fsdp2(config))
    fsdp_config = result.get("fsdp_config") or {}
    return {"result": result, "items": [list(item) for item in fsdp_config.items()], "logs": logs}


def run_command(tmp_path, config_text, argv, existing_output=None):
    config_file = tmp_path / "config.yaml"
    config_file.write_text(config_text, encoding="utf-8")
    output_file = tmp_path / "new.yaml"
    if existing_output is not None:
        output_file.write_text(existing_output, encoding="utf-8")
    argv = [arg.replace("CONFIG", str(config_file)).replace("OUTPUT", str(output_file)) for arg in argv]
    args = to_fsdp2_command_parser().parse_args(argv)

    def call():
        try:
            to_fsdp2_command(args)
        except Exception as e:
            return f"{type(e).__name__}: {e}".replace(str(tmp_path), "TMP")
        return None

    error, logs = capture_logs(call)
    shown = {"error": error, "logs": logs}
    for name, path in (("config", config_file), ("output", output_file)):
        shown[name] = path.read_bytes().decode("utf-8").splitlines() if path.exists() else None
    return shown


def scenario_convert_all_fsdp1_keys():
    return convert_with_logs(
        {
            "distributed_type": "FSDP",
            "fsdp_config": {
                "fsdp_activation_checkpointing": False,
                "fsdp_auto_wrap_policy": "SIZE_BASED_WRAP",
                "fsdp_backward_prefetch": "BACKWARD_POST",
                "fsdp_cpu_ram_efficient_loading": True,
                "fsdp_forward_prefetch": True,
                "fsdp_min_num_params": 100000000,
                "fsdp_offload_params": True,
                "fsdp_sharding_strategy": "HYBRID_SHARD_ZERO2",
                "fsdp_state_dict_type": "FULL_STATE_DICT",
                "fsdp_sync_module_states": False,
                "fsdp_transformer_layer_cls_to_wrap": "BertLayer,GPT2Block",
                "fsdp_use_orig_params": False,
            },
        }
    )


def scenario_convert_numeric_sharding_strategy():
    return convert_with_logs({"fsdp_config": {"fsdp_sharding_strategy": 1}})


def scenario_convert_lowercase_sharding_strategy():
    return convert_with_logs({"fsdp_config": {"fsdp_sharding_strategy": "full_shard"}})


def scenario_convert_sharding_strategy_then_reshard_after_forward():
    return convert_with_logs(
        {"fsdp_config": {"fsdp_sharding_strategy": "FULL_SHARD", "fsdp_reshard_after_forward": "NO_SHARD"}}
    )


def scenario_convert_reshard_after_forward_then_sharding_strategy():
    return convert_with_logs(
        {"fsdp_config": {"fsdp_reshard_after_forward": "NO_SHARD", "fsdp_sharding_strategy": "FULL_SHARD"}}
    )


def scenario_convert_version_first_key_order():
    return convert_with_logs(
        {"fsdp_config": {"fsdp_version": 1, "fsdp_use_orig_params": True, "fsdp_offload_params": False}}
    )


def scenario_convert_version_last_key_order():
    return convert_with_logs({"fsdp_config": {"fsdp_offload_params": False, "fsdp_version": 1}})


def scenario_convert_version_given_as_string_2():
    return convert_with_logs({"fsdp_config": {"fsdp_version": "2", "fsdp_sharding_strategy": "NO_SHARD"}})


def scenario_convert_version_3():
    return convert_with_logs({"fsdp_config": {"fsdp_version": 3, "fsdp_use_orig_params": True}})


def scenario_convert_fsdp_config_none():
    return convert_with_logs({"distributed_type": "FSDP", "fsdp_config": None})


def scenario_convert_none_values_in_fsdp_config():
    return convert_with_logs(
        {"fsdp_config": {"fsdp_sharding_strategy": None, "fsdp_ignored_modules": None, "fsdp_backward_prefetch": None}}
    )


def scenario_convert_input_dict_after_conversion():
    config = {"num_processes": 4, "fsdp_config": {"fsdp_sharding_strategy": "SHARD_GRAD_OP"}}
    convert_config_to_fsdp2(config)
    return config


def scenario_parser_unknown_option():
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        try:
            to_fsdp2_command_parser().parse_args(["--config_file", "config.yaml", "--unknown_option"])
        except SystemExit as e:
            return {"exit_code": e.code, "names_option": "--unknown_option" in stderr.getvalue()}
    return "no exit"


def scenario_parser_parsed_namespace_items():
    args = to_fsdp2_command_parser().parse_args(["--config_file", "config.yaml", "--overwrite"])
    return [args.config_file, args.overwrite, args.output_file]


def scenario_command_nested_and_list_values(tmp_path):
    text = yaml.safe_dump(
        {
            "tpu_env": [],
            "mixed_precision": "no",
            "use_cpu": False,
            "fsdp_config": {
                "fsdp_sharding_strategy": "HYBRID_SHARD",
                "fsdp_ignored_modules": None,
                "fsdp_transformer_layer_cls_to_wrap": "BertLayer",
                "fsdp_sync_module_states": True,
            },
        }
    )
    return run_command(tmp_path, text, ["--config_file", "CONFIG", "--output_file", "OUTPUT"])


def scenario_command_flow_style_input(tmp_path):
    text = "{fsdp_config: {fsdp_sharding_strategy: NO_SHARD, fsdp_use_orig_params: true}, num_processes: 1}\n"
    return run_command(tmp_path, text, ["--config_file", "CONFIG", "--overwrite"])


def scenario_command_config_with_comment_only(tmp_path):
    return run_command(tmp_path, "# nothing here\n", ["--config_file", "CONFIG", "--output_file", "OUTPUT"])


def scenario_command_empty_config_with_overwrite(tmp_path):
    return run_command(tmp_path, "", ["--config_file", "CONFIG", "--overwrite"])


def scenario_command_existing_output_without_overwrite(tmp_path):
    return run_command(
        tmp_path,
        "fsdp_config:\n  fsdp_sharding_strategy: FULL_SHARD\n",
        ["--config_file", "CONFIG", "--output_file", "OUTPUT"],
        existing_output="stale: true\n",
    )


def scenario_command_already_fsdp2_written_to_output(tmp_path):
    return run_command(
        tmp_path,
        "fsdp_config:\n  fsdp_version: 2\n  fsdp_sharding_strategy: FULL_SHARD\nnum_processes: 1\n",
        ["--config_file", "CONFIG", "--output_file", "OUTPUT"],
    )


def scenario_command_missing_config_relative_path():
    args = to_fsdp2_command_parser().parse_args(["--config_file", "nanolize_missing_fsdp_config.yaml"])
    to_fsdp2_command(args)
