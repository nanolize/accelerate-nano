#!/usr/bin/env python

# Copyright 2022 The HuggingFace Team. All rights reserved.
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
import os
import platform
import subprocess
from shutil import which

import numpy as np
import psutil
import torch

from accelerate import __version__ as version
from accelerate.commands.config import default_config_file, load_config_from_file

from ..utils import (
    is_mlu_available,
    is_mps_available,
    is_musa_available,
    is_neuron_available,
    is_npu_available,
    is_sdaa_available,
    is_supa_available,
    is_xpu_available,
)


def env_command_parser(subparsers=None):
    if subparsers is not None:
        parser = subparsers.add_parser("env")
        parser.set_defaults(func=env_command)
    else:
        parser = argparse.ArgumentParser("Accelerate env command")

    parser.add_argument(
        "--config_file", default=None, help="The config file to use for the default values in the launching script."
    )
    return parser


def env_command(args):
    # In the order of preference for the reported accelerator.
    available = {
        "SUPA": is_supa_available(),
        "CUDA": torch.cuda.is_available(),
        "XPU": is_xpu_available(),
        "MLU": is_mlu_available(),
        "SDAA": is_sdaa_available(),
        "MUSA": is_musa_available(),
        "NPU": is_npu_available(),
        "NEURON": is_neuron_available(),
        "MPS": is_mps_available(),
    }

    accelerate_config = "Not found"
    if args.config_file is not None or os.path.isfile(default_config_file):
        accelerate_config = load_config_from_file(args.config_file).to_dict()

    info = {
        "`Accelerate` version": version,
        "Platform": platform.platform(),
        "`accelerate` bash location": which("accelerate") or "Not found",
        "Python version": platform.python_version(),
        "Numpy version": np.__version__,
        "PyTorch version": f"{torch.__version__}",
        "PyTorch accelerator": next((name for name, found in available.items() if found), "N/A"),
        "System RAM": f"{psutil.virtual_memory().total / 1024**3:.2f} GB",
    }
    if available["SUPA"]:
        info["SUPA type"] = torch.supa.get_device_name()
    elif available["CUDA"]:
        info["GPU type"] = torch.cuda.get_device_name()
    elif available["XPU"]:
        info["XPU type"] = torch.xpu.get_device_name()
    elif available["MLU"]:
        info["MLU type"] = torch.mlu.get_device_name()
    elif available["SDAA"]:
        info["SDAA type"] = torch.sdaa.get_device_name()
    elif available["MUSA"]:
        info["MUSA type"] = torch.musa.get_device_name()
    elif available["NEURON"]:
        info["NEURON type"] = torch.neuron.get_device_name()
    elif available["MPS"]:
        try:
            mps_type = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except Exception:
            mps_type = platform.processor() or "Apple Silicon"
        info["MPS type"] = mps_type
    elif available["NPU"]:
        info["CANN version"] = torch.version.cann

    print("\nCopy-and-paste the text below in your GitHub issue\n")
    print("\n".join([f"- {prop}: {val}" for prop, val in info.items()]))

    print("- `Accelerate` default config:" if args.config_file is None else "- `Accelerate` config passed:")
    if isinstance(accelerate_config, dict):
        print("\n".join([f"\t- {prop}: {val}" for prop, val in accelerate_config.items()]))
    else:
        print(f"\t{accelerate_config}")

    info["`Accelerate` configs"] = accelerate_config
    return info


def main() -> int:
    env_command(env_command_parser().parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
