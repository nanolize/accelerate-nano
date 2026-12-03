"""Stands for tests/test_cli.py::AccelerateLauncherTester::test_validate_launch_command.

The original validated the arguments with a private function; here the public `launch_command`
does it, which fills the arguments in place and then launches the script. The script `test.py`
of the original's command line is a file of the directory the test runs in.
"""

from pathlib import Path

from accelerate.commands.launch import launch_command, launch_command_parser


TEST_CONFIG_PATH = Path(__file__).resolve().parents[2] / "test_configs"


def test_validate_launch_command(tmp_path, monkeypatch):
    """Test that the validation function combines args and defaults."""
    (tmp_path / "test.py").write_text("", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    parser = launch_command_parser()
    args = parser.parse_args(
        [
            "--num-processes",
            "2",
            "--deepspeed_config_file",
            "path/to/be/accepted",
            "--config-file",
            str(TEST_CONFIG_PATH / "validate_launch_cmd.yaml"),
            "test.py",
        ]
    )
    assert not args.debug
    assert args.fsdp_sync_module_states
    launch_command(args)
    assert args.debug
    assert 2 == args.num_processes
    assert not args.fsdp_sync_module_states
    assert "path/to/be/accepted" == args.deepspeed_config_file
