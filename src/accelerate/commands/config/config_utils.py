#!/usr/bin/env python

# Copyright 2021 The HuggingFace Team. All rights reserved.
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

from ...utils.constants import TORCH_DYNAMO_MODES
from ...utils.dataclasses import (
    ComputeEnvironment,
    DistributedType,
    DynamoBackend,
    FP8BackendType,
    PrecisionType,
    SageMakerDistributedType,
)
from ..menu import BulletMenu


DYNAMO_BACKENDS = [
    "EAGER",
    "AOT_EAGER",
    "INDUCTOR",
    "AOT_TS_NVFUSER",
    "NVPRIMS_NVFUSER",
    "CUDAGRAPHS",
    "OFI",
    "FX2TRT",
    "ONNXRT",
    "TENSORRT",
    "AOT_TORCHXLA_TRACE_ONCE",
    "TORHCHXLA_TRACE_ONCE",
    "TVM",
]

CONFIG_FILE_LOCATION_HELP = (
    "Will default to a file named default_config.yaml in the cache "
    "location, which is the content of the environment `HF_HOME` suffixed with 'accelerate', or if you don't have "
    "such an environment variable, your cache directory ('~/.cache' or the content of `XDG_CACHE_HOME`) suffixed "
    "with 'huggingface'."
)


def _ask_field(input_text, convert_value=None, default=None, error_message=None):
    """Asks until the answer converts; an empty answer gives `default` when that is not None."""
    while True:
        result = input(input_text)
        try:
            if default is not None and len(result) == 0:
                return default
            return convert_value(result) if convert_value is not None else result
        except Exception:
            if error_message is not None:
                print(error_message)


def _ask_options(input_text, options=[], convert_value=None, default=0):
    """Shows a menu and returns the index of the chosen option, converted."""
    result = BulletMenu(input_text, options).run(default_choice=default)
    return convert_value(result) if convert_value is not None else result


def _ask_yes_no(input_text, default=False, error_message="Please enter yes or no."):
    return _ask_field(input_text, _convert_yes_no_to_bool, default=default, error_message=error_message)


def _ask_int(input_text, default=1):
    return _ask_field(input_text, int, default=default, error_message="Please enter an integer.")


def _ask_choice(input_text, options, default=0):
    return _ask_options(input_text, options, lambda x: options[int(x)], default=default)


def _ask_dynamo_config(mode_default=0):
    """Returns (dynamo config, whether dynamo is used)."""
    dynamo_config = {}
    use_dynamo = _ask_yes_no("Do you wish to optimize your script with torch dynamo?[yes/NO]:")
    if use_dynamo:
        dynamo_config["dynamo_backend"] = _ask_options(
            "Which dynamo backend would you like to use?",
            [x.lower() for x in DYNAMO_BACKENDS],
            _convert_dynamo_backend,
            default=2,
        )
        if _ask_yes_no("Do you want to customize the defaults sent to torch.compile? [yes/NO]: "):
            dynamo_config["dynamo_mode"] = _ask_choice(
                "Which mode do you want to use?", TORCH_DYNAMO_MODES, default=mode_default
            )
            dynamo_config["dynamo_use_fullgraph"] = _ask_yes_no(
                "Do you want the fullgraph mode or it is ok to break model into several subgraphs? [yes/NO]: "
            )
            dynamo_config["dynamo_use_dynamic"] = _ask_yes_no(
                "Do you want to enable dynamic shape tracing? [yes/NO]: "
            )
            dynamo_config["dynamo_use_regional_compilation"] = _ask_yes_no(
                "Do you want to enable regional compilation? [yes/NO]: "
            )
    return dynamo_config, use_dynamo


def _convert_compute_environment(value):
    return ComputeEnvironment(["LOCAL_MACHINE", "AMAZON_SAGEMAKER"][int(value)])


def _convert_distributed_mode(value):
    return DistributedType(
        [
            "NO",
            "MULTI_CPU",
            "MULTI_XPU",
            "MULTI_HPU",
            "MULTI_GPU",
            "MULTI_NPU",
            "MULTI_MLU",
            "MULTI_SDAA",
            "MULTI_MUSA",
            "MULTI_NEURON",
            "XLA",
            "MULTI_SUPA",
        ][int(value)]
    )


def _convert_dynamo_backend(value):
    return DynamoBackend(DYNAMO_BACKENDS[int(value)]).value


def _convert_mixed_precision(value):
    return PrecisionType(["no", "fp16", "bf16", "fp8"][int(value)])


def _convert_sagemaker_distributed_mode(value):
    return SageMakerDistributedType(["NO", "DATA_PARALLEL", "MODEL_PARALLEL"][int(value)])


def _convert_fp8_backend(value):
    return FP8BackendType(["AO", "TE"][int(value)])


def _convert_yes_no_to_bool(value):
    return {"yes": True, "no": False}[value.lower()]


class SubcommandHelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Leaves the `<command> [<args>] ` of the main parser out of the usage of a subcommand."""

    def _format_usage(self, usage, actions, groups, prefix):
        return super()._format_usage(usage, actions, groups, prefix).replace("<command> [<args>] ", "")
