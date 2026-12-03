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

import unittest

import yaml

from accelerate.commands.to_fsdp2 import to_fsdp2_command, to_fsdp2_command_parser


def test_config_already_fsdp2(tmp_path):
    config_file = tmp_path / "latest_fsdp.yaml"
    output_file = tmp_path / "output.yaml"
    with open(config_file, "w", encoding="utf-8") as f:
        yaml.dump({"fsdp_config": {"fsdp_version": 2}}, f)

    parser = to_fsdp2_command_parser()
    args = parser.parse_args(
        [
            "--config_file",
            str(config_file),
            "--output_file",
            str(output_file),
        ]
    )

    with unittest.TestCase().assertLogs(level="WARNING") as cm:
        to_fsdp2_command(args)

    assert "Config already specifies FSDP2, skipping conversion..." in cm.output[0]
