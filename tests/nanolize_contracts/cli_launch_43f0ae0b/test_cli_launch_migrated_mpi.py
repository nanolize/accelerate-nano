"""Stands for tests/test_cli.py::AccelerateLauncherTester::test_mpi_multicpu_config_cmd.

The original validated the arguments with a private function and replaced the lookup of the MPI
program. Here the public `launch_command` validates the same arguments (it fills them in place
before it launches), and a stand-in `mpirun` program on PATH answers `--version` like Intel MPI.
"""

import os
import stat
import sys
from pathlib import Path

from accelerate.commands.launch import launch_command, launch_command_parser
from accelerate.test_utils.testing import path_in_accelerate_package
from accelerate.utils.launch import prepare_simple_launcher_cmd_env


TEST_CONFIG_PATH = Path(__file__).resolve().parents[2] / "test_configs"


def test_mpi_multicpu_config_cmd(tmp_path, monkeypatch):
    test_file_path = path_in_accelerate_package("test_utils", "scripts", "test_cli.py")
    mpi_config_path = str(TEST_CONFIG_PATH / "0_28_0_mpi.yaml")
    test_file_arg = "--cpu"

    # A program named mpirun that reports itself as Intel MPI and records what it is asked to run.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    record = tmp_path / "mpirun_args.txt"
    mpirun = bin_dir / "mpirun"
    mpirun.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then\n'
        '  echo "Intel MPI"\n'
        "  exit 0\n"
        "fi\n"
        f"printf '%s\\n' \"$@\" > '{record}'\n",
        encoding="utf-8",
        newline="\n",
    )
    mpirun.chmod(mpirun.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))

    previous_argv = sys.argv
    # The original assigned `args.config_file` after parsing; the same file is named on the command line here.
    sys.argv = ["accelerate", "--config_file", mpi_config_path, str(test_file_path), test_file_arg]
    try:
        parser = launch_command_parser()
        args = parser.parse_args()
    finally:
        sys.argv = previous_argv
    launch_command(args)

    cmd, _ = prepare_simple_launcher_cmd_env(args)

    # Verify the mpirun command args
    expected_mpirun_cmd = ["mpirun", "-f", "/home/user/hostfile", "-ppn", "4", "-n", "16"]
    assert len(cmd) > len(expected_mpirun_cmd)
    generated_mpirun_cmd = cmd[0 : len(expected_mpirun_cmd)]
    assert expected_mpirun_cmd == generated_mpirun_cmd

    # Verify the python script and args in the mpirun command
    python_script_cmd = cmd[len(expected_mpirun_cmd) :]
    assert len(python_script_cmd) == 3
    assert python_script_cmd[1] == str(test_file_path)
    assert python_script_cmd[2] == test_file_arg

    # The launch itself handed the same command to the MPI program.
    launched = record.read_text(encoding="utf-8").splitlines()
    assert launched == cmd[1:]
