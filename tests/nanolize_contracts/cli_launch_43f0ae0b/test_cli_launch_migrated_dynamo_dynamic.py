"""Stands for tests/test_cli.py::AccelerateLauncherTester::test_launch_keeps_dynamo_dynamic_unset_by_default.

The original validated the arguments with a private function; here the public `launch_command`
does it, which fills the arguments in place and then launches the script.
"""

import os

from accelerate.commands.launch import launch_command, launch_command_parser
from accelerate.test_utils.testing import path_in_accelerate_package
from accelerate.utils import TorchDynamoPlugin
from accelerate.utils.launch import prepare_simple_launcher_cmd_env


def test_launch_keeps_dynamo_dynamic_unset_by_default(monkeypatch):
    """
    Without `--dynamo_use_dynamic`, the launcher leaves `dynamic` unset so `torch.compile` keeps its default.
    """
    test_file_path = path_in_accelerate_package("test_utils", "scripts", "test_cli.py")
    parser = launch_command_parser()
    monkeypatch.delenv("ACCELERATE_DYNAMO_USE_DYNAMIC", raising=False)

    for flags, expected in (([], None), (["--dynamo_use_dynamic"], True)):
        args = parser.parse_args(["--dynamo_backend", "eager", *flags, str(test_file_path)])
        launch_command(args)
        _, current_env = prepare_simple_launcher_cmd_env(args)
        saved_env = dict(os.environ)
        os.environ.clear()
        os.environ.update(current_env)
        try:
            assert TorchDynamoPlugin().dynamic is expected
        finally:
            os.environ.clear()
            os.environ.update(saved_env)
