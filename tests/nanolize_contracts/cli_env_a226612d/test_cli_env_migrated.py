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

"""Stands for tests/test_cli.py::EnvCommandTester::test_executable_not_found.

The original put ``None`` in the place of the executable lookup; here the same
lookup result is reached the way a user reaches it: no ``accelerate`` executable
is on the PATH.
"""

from accelerate.commands import env as accelerate_env_cmd


def test_executable_not_found(monkeypatch, tmp_path):
    # An empty directory as the whole PATH: no `accelerate` executable can be found.
    monkeypatch.setenv("PATH", str(tmp_path))

    args = accelerate_env_cmd.env_command_parser().parse_args([])

    info = accelerate_env_cmd.env_command(args)

    assert info["`accelerate` bash location"] == "Not found"
