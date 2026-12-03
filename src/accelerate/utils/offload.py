# Copyright 2022 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0; see the LICENSE file of the repository.

import json
import os
from collections.abc import Mapping
from typing import Optional, Union

import numpy as np
import torch
from safetensors import safe_open


def _numpy_dtype(dtype: str) -> str:
    # NumPy has neither bfloat16 nor the float8 types; their bytes are stored as integers of the same width.
    if dtype == "bfloat16":
        return "int16"
    if dtype.startswith("float8_"):
        return "int8"
    return dtype


def offload_weight(weight, weight_name, offload_folder, index=None):
    # Writes `<offload_folder>/<weight_name>.dat` and records dtype and shape in `index`, when one is given.
    dtype = str(weight.dtype).removeprefix("torch.")
    stored_dtype = _numpy_dtype(dtype)
    if stored_dtype != dtype:
        weight = weight.view(getattr(torch, stored_dtype))
    array = weight.cpu().numpy()
    if index is not None:
        index[weight_name] = {
            "dtype": dtype if stored_dtype != dtype else str(array.dtype),
            "shape": list(array.shape),
        }
    if array.ndim == 0:
        array = array[None]
    file_array = np.memmap(
        os.path.join(offload_folder, f"{weight_name}.dat"), dtype=array.dtype, mode="w+", shape=array.shape
    )
    file_array[:] = array[:]
    file_array.flush()
    return index


def load_offloaded_weight(weight_file, weight_info):
    shape = tuple(weight_info["shape"])
    dtype = weight_info["dtype"]
    # A memory map cannot have 0 dimensions, so scalars are stored with shape (1,).
    weight = np.memmap(weight_file, dtype=_numpy_dtype(dtype), shape=shape or (1,), mode="r")
    if not shape:
        weight = weight[0]
    weight = torch.tensor(weight)
    if _numpy_dtype(dtype) != dtype:
        weight = weight.view(getattr(torch, dtype))
    return weight


def save_offload_index(index, offload_folder):
    # Merges into the `index.json` that is already in the folder.
    if not index:
        return

    offload_index_file = os.path.join(offload_folder, "index.json")
    current_index = {}
    if os.path.isfile(offload_index_file):
        with open(offload_index_file, encoding="utf-8") as f:
            current_index = json.load(f)
    current_index.update(index)

    with open(offload_index_file, "w", encoding="utf-8") as f:
        json.dump(current_index, f, indent=2)


def offload_state_dict(save_dir: Union[str, os.PathLike], state_dict: dict[str, torch.Tensor]):
    os.makedirs(save_dir, exist_ok=True)
    index = {}
    for name, parameter in state_dict.items():
        index = offload_weight(parameter, name, save_dir, index=index)
    save_offload_index(index, save_dir)


class PrefixedDataset(Mapping):
    def __init__(self, dataset: Mapping, prefix: str):
        self.dataset = dataset
        self.prefix = prefix

    def __getitem__(self, key):
        return self.dataset[f"{self.prefix}{key}"]

    def __iter__(self):
        return iter([key for key in self.dataset if key.startswith(self.prefix)])

    def __len__(self):
        return len(self.dataset)


class OffloadedWeightsLoader(Mapping):
    # `index` maps a weight name to its dtype and shape (a `.dat` file in `save_folder`) or to a
    # `safetensors_file` (with an optional `weight_name` in it); `state_dict` entries take priority.
    def __init__(
        self,
        state_dict: Optional[dict[str, torch.Tensor]] = None,
        save_folder: Optional[Union[str, os.PathLike]] = None,
        index: Optional[Mapping] = None,
        device=None,
    ):
        if state_dict is None and save_folder is None and index is None:
            raise ValueError("Need either a `state_dict`, a `save_folder` or an `index` containing offloaded weights.")

        self.state_dict = {} if state_dict is None else state_dict
        self.save_folder = save_folder
        if index is None and save_folder is not None:
            with open(os.path.join(save_folder, "index.json")) as f:
                index = json.load(f)
        self.index = {} if index is None else index
        self.all_keys = list(self.state_dict) + [key for key in self.index if key not in self.state_dict]
        self.device = device

    def __getitem__(self, key: str):
        if key in self.state_dict:
            return self.state_dict[key]
        weight_info = self.index[key]
        if weight_info.get("safetensors_file") is None:
            return load_offloaded_weight(os.path.join(self.save_folder, f"{key}.dat"), weight_info)

        device = "cpu" if self.device is None else self.device
        weight_name = weight_info.get("weight_name", key)
        try:
            with safe_open(weight_info["safetensors_file"], framework="pt", device=device) as f:
                tensor = f.get_tensor(weight_name)
        except TypeError:
            # some dtypes cannot be loaded directly on some devices (bf16 on mps): go through the CPU
            with safe_open(weight_info["safetensors_file"], framework="pt", device="cpu") as f:
                tensor = f.get_tensor(weight_name)

        if "dtype" in weight_info:
            tensor = tensor.to(getattr(torch, weight_info["dtype"]))
        if tensor.device != torch.device(device):
            tensor = tensor.to(device)
        return tensor

    def __iter__(self):
        return iter(self.all_keys)

    def __len__(self):
        return len(self.all_keys)


def extract_submodules_state_dict(state_dict: dict[str, torch.Tensor], submodule_names: list[str]):
    # Matches `name` and `name.*` only, so that "h.1" does not take the weights of "h.10".
    result = {}
    for module_name in submodule_names:
        result.update(
            {
                key: param
                for key, param in state_dict.items()
                if key == module_name or key.startswith(module_name + ".")
            }
        )
    return result
