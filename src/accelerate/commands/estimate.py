#!/usr/bin/env python

# Copyright 2023 The HuggingFace Team. All rights reserved.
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
from typing import Optional

import torch
from huggingface_hub import model_info
from huggingface_hub.utils import EntryNotFoundError, GatedRepoError, RepositoryNotFoundError

from accelerate import init_empty_weights
from accelerate.commands.utils import CustomArgumentParser
from accelerate.utils import (
    calculate_maximum_sizes,
    convert_bytes,
    is_timm_available,
    is_transformers_available,
)


if is_transformers_available():
    import transformers
    from transformers import AutoConfig, AutoModel

if is_timm_available():
    import timm


def verify_on_hub(repo: str, token: Optional[str] = None):
    """Returns the model info, or `"gated"` / `"repo"` when the repo is gated / missing."""
    try:
        return model_info(repo, token=token)
    except (OSError, GatedRepoError):
        return "gated"
    except RepositoryNotFoundError:
        return "repo"


def check_has_model(error):
    """Names the library ("timm", "transformers" or "unknown") whose loader raised `error` for a repo without model."""
    message = str(error)
    if is_timm_available() and (
        (isinstance(error, RuntimeError) and "Unknown model" in message)
        or isinstance(error, EntryNotFoundError)
        or (isinstance(error, KeyError) and "architecture" in message)
    ):
        return "timm"
    if (
        is_transformers_available()
        and isinstance(error, (OSError, ValueError))
        and ("does not appear to have a file named" in message or "Unrecognized model in" in message)
    ):
        return "transformers"
    return "unknown"


def add_timm_hub_prefix(model_name: str) -> str:
    if ":" in model_name or "/" not in model_name:
        return model_name
    return f"hf-hub:{model_name}"


def create_empty_model(
    model_name: str, library_name: str, trust_remote_code: bool = False, access_token: Optional[str] = None
):
    info = verify_on_hub(model_name, access_token)
    if info == "gated":
        raise OSError(
            f"Repo for model `{model_name}` is gated. You must be authenticated to access it. Please run `huggingface-cli login`."
        )
    if info == "repo":
        raise OSError(
            f"Repo for model `{model_name}` does not exist on the Hub. If you are trying to access a private repo,"
            " make sure you are authenticated via `huggingface-cli login` and have access."
        )
    if library_name is None:
        library_name = getattr(info, "library_name", False)
        if not library_name:
            raise ValueError(
                f"Model `{model_name}` does not have any library metadata on the Hub, please manually pass in a `--library_name` to use (such as `transformers`)"
            )
    if library_name == "transformers":
        if not is_transformers_available():
            raise ImportError(
                f"To check `{model_name}`, `transformers` must be installed. Please install it via `pip install transformers`"
            )
        print(f"Loading pretrained config for `{model_name}` from `transformers`...")
        if info.config is None:
            raise RuntimeError(f"Tried to load `{model_name}` with `transformers` but it does not have any metadata.")

        auto_map = info.config.get("auto_map", False)
        config = AutoConfig.from_pretrained(model_name, trust_remote_code=trust_remote_code, token=access_token)
        with init_empty_weights():
            constructor = AutoModel
            # Remote code declares the class to build under the first `AutoModelFor...` key of its auto map.
            if isinstance(auto_map, dict):
                name = next((key for key in auto_map if key.startswith("AutoModelFor")), None)
                if name is not None:
                    constructor = getattr(transformers, name)
            return constructor.from_config(config, torch_dtype=torch.float32, trust_remote_code=trust_remote_code)
    if library_name == "timm":
        if not is_timm_available():
            raise ImportError(
                f"To check `{model_name}`, `timm` must be installed. Please install it via `pip install timm`"
            )
        print(f"Loading pretrained config for `{model_name}` from `timm`...")
        with init_empty_weights():
            return timm.create_model(add_timm_hub_prefix(model_name), pretrained=False)
    raise ValueError(
        f"Library `{library_name}` is not supported yet, please open an issue on GitHub for us to add support."
    )


def create_ascii_table(headers: list, rows: list, title: str):
    widths = [max(len(value) for value in column) for column in zip(headers, *rows)]

    def rule(left, middle, right, extra=0):
        return left + middle.join("─" * width for width in widths) + "─" * extra + right

    # A title wider than the columns stretches the last column, by twice the excess over the unstretched rule.
    excess = 0
    if len(title) > sum(widths):
        excess = abs(len(title) - len(rule("├", "┼", "┤")))
        widths[-1] += excess
    separator = rule("├", "┼", "┤", excess)
    lines = [rule("┌", "─", "┐", excess), f"│{title.center(len(separator) - 2)}│", rule("├", "┬", "┤", excess)]
    widths[-1] += excess

    def cells(texts):
        return "│" + "│".join(text.center(width) for text, width in zip(texts, widths)) + "│"

    lines += [cells(headers), separator, *map(cells, rows), rule("└", "┴", "┘")]
    return "\n".join(lines)


def estimate_command_parser(subparsers=None):
    if subparsers is not None:
        parser = subparsers.add_parser("estimate-memory")
        parser.set_defaults(func=estimate_command)
    else:
        parser = CustomArgumentParser(
            description="Model size estimator for fitting a model onto device(e.g. cuda, xpu) memory."
        )

    parser.add_argument("model_name", type=str, help="The model name on the Hugging Face Hub.")
    parser.add_argument(
        "--library_name",
        type=str,
        help="The library the model has an integration with, such as `transformers`, needed only if this information is not stored on the Hub.",
        choices=["timm", "transformers"],
    )
    parser.add_argument(
        "--dtypes",
        type=str,
        nargs="+",
        default=["float32", "float16", "int8", "int4"],
        help="The dtypes to use for the model, must be one (or many) of `float32`, `float16`, `int8`, and `int4`",
        choices=["float32", "float16", "int8", "int4"],
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="""Whether or not to allow for custom models defined on the Hub in their own modeling files. This flag
                should only be used for repositories you trust and in which you have read the code, as it will execute
                code present on the Hub on your local machine.""",
        default=False,
    )
    return parser


def estimate_training_usage(bytes: int, mixed_precision: str) -> dict:
    """Bytes needed while training with Adam, per stage; `bytes` is the float32 model size. -1: no estimate."""
    if mixed_precision == "float32":
        return {"model": bytes, "optimizer": bytes * 2, "gradients": bytes, "step": bytes * 4}
    if mixed_precision in ("float16", "bfloat16", "fp8"):
        # Weights and optimizer states stay in full precision, the gradients add a half precision copy.
        return {"model": bytes, "optimizer": bytes * 2, "gradients": bytes + bytes // 2, "step": bytes * 2}
    return {"model": -1, "optimizer": -1, "gradients": -1, "step": -1}


def gather_data(args):
    """Rows of [dtype, largest layer bytes, total bytes, training usage dict], one per requested dtype."""
    try:
        model = create_empty_model(
            args.model_name, library_name=args.library_name, trust_remote_code=args.trust_remote_code
        )
    except (RuntimeError, OSError, ValueError, KeyError) as e:
        library = check_has_model(e)
        if library != "unknown":
            raise RuntimeError(
                f"Tried to load `{args.model_name}` with `{library}` but a possible model to load was not found inside the repo."
            )
        raise e

    total_size, largest_layer = calculate_maximum_sizes(model)

    data = []
    for dtype in args.dtypes:
        dtype_total_size = total_size
        dtype_largest_layer = largest_layer[0]
        divisor = {"float16": 2, "int8": 4, "int4": 8}.get(dtype)
        if divisor:
            dtype_total_size /= divisor
            dtype_largest_layer /= divisor
        data.append([dtype, dtype_largest_layer, dtype_total_size, estimate_training_usage(total_size, dtype)])
    return data


def estimate_command(args):
    data = gather_data(args)
    for row in data:
        for i, item in enumerate(row):
            if isinstance(item, (int, float)):
                row[i] = convert_bytes(item)
            elif isinstance(item, dict):
                training_usage = max(item.values())
                row[i] = convert_bytes(training_usage) if training_usage != -1 else "N/A"

    headers = ["dtype", "Largest Layer", "Total Size", "Training using Adam"]
    print(create_ascii_table(headers, data, f"Memory Usage for loading `{args.model_name}`"))


def main():
    estimate_command(estimate_command_parser().parse_args())


if __name__ == "__main__":
    main()
