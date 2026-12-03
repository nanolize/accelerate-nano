import sys
from pathlib import Path

import torch
from torchao.float8 import convert_to_float8_training


sys.path.append(str(Path(__file__).resolve().parent.parent))

from fp8_common import *  # noqa: E402, F403


def convert_to_float8(model):
    linears = [name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)]
    # Converting the first and last linear layers can keep the model from converging
    skipped = set(linears[:1] + linears[-1:])

    def is_convertible(module, fqn):
        if isinstance(module, torch.nn.Linear) and (module.in_features % 16 or module.out_features % 16):
            return False
        return fqn not in skipped

    convert_to_float8_training(model, module_filter_fn=is_convertible)
