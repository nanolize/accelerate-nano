"""Stands for tests/test_cli.py::AccelerateLauncherTester::test_cpu_launch_sets_kmp_env.

The original validated the arguments with a private function; here the public `launch_command`
does it, which fills the arguments in place and then launches the script.
"""

from accelerate.commands.launch import launch_command, launch_command_parser
from accelerate.test_utils.testing import path_in_accelerate_package
from accelerate.utils.launch import prepare_simple_launcher_cmd_env


def test_cpu_launch_sets_kmp_env(monkeypatch):
    """
    `accelerate launch --cpu` sets the Intel OpenMP variables, and a launch without it leaves them alone.
    """
    test_file_path = path_in_accelerate_package("test_utils", "scripts", "test_cli.py")
    parser = launch_command_parser()
    monkeypatch.delenv("KMP_AFFINITY", raising=False)
    monkeypatch.delenv("KMP_BLOCKTIME", raising=False)

    args = parser.parse_args(["--cpu", str(test_file_path)])
    launch_command(args)
    assert args.num_processes == 1
    assert not args.multi_gpu
    _, current_env = prepare_simple_launcher_cmd_env(args)
    assert current_env["KMP_AFFINITY"] == "granularity=fine,compact,1,0"
    assert current_env["KMP_BLOCKTIME"] == "1"

    args = parser.parse_args([str(test_file_path)])
    launch_command(args)
    _, current_env = prepare_simple_launcher_cmd_env(args)
    assert "KMP_AFFINITY" not in current_env
    assert "KMP_BLOCKTIME" not in current_env
