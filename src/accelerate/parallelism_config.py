# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0; see the LICENSE file of the repository.

import copy
import os
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Optional, Union

from accelerate.utils.dataclasses import (
    DeepSpeedSequenceParallelConfig,
    DistributedType,
    TorchContextParallelConfig,
    TorchTensorParallelConfig,
)


if TYPE_CHECKING:
    from accelerate import Accelerator

# the order of the dimensions in the device mesh
_MESH_ORDER = ["dp_replicate", "dp_shard", "cp", "sp", "tp"]


@dataclass
class ParallelismConfig:
    # A size left to None is read from PARALLELISM_CONFIG_<NAME> and defaults to 1 (the dimension is off).
    # dp_replicate > 1 with dp_shard > 1 is HSDP, dp_shard > 1 alone FSDP; cp and sp exclude each other.
    dp_replicate_size: Optional[int] = None
    dp_shard_size: Optional[int] = None
    tp_size: Optional[int] = None
    cp_size: Optional[int] = None
    cp_backend: Literal["torch"] = None
    sp_size: Optional[int] = None
    sp_backend: Literal["deepspeed"] = None

    tp_handler: Union[None, TorchTensorParallelConfig] = None
    cp_handler: Union[None, TorchContextParallelConfig] = None
    sp_handler: Union[None, DeepSpeedSequenceParallelConfig] = None

    device_mesh = None

    def __repr__(self):
        return (
            "ParallelismConfig(\n "
            f"\tdp_replicate_size={self.dp_replicate_size},\n"
            f"\tdp_shard_size={self.dp_shard_size},\n"
            f"\ttp_size={self.tp_size},\n"
            f"\tcp_size={self.cp_size},\n"
            f"\tcp_backend={self.cp_backend},\n"
            f"\tsp_size={self.sp_size},\n"
            f"\tsp_backend={self.sp_backend},\n"
            f"\ttotal_size={self.total_size}\n"
            f"\ttp_handler={self.tp_handler},\n"
            f"\tcp_handler={self.cp_handler})\n"
        )

    def to_json(self):
        return copy.deepcopy(
            {
                k: copy.deepcopy(v.__dict__) if hasattr(v, "__dict__") else v
                for k, v in self.__dict__.items()
                if k != "device_mesh"
            }
        )

    def _enabled(self, *names):
        sizes = self.__dict__
        return [name for name in names if sizes[name + "_size"] > 1]

    def _size(self, name):
        return getattr(self, f"{name}_size")

    @property
    def dp_dim_names(self):
        return self._enabled("dp_replicate", "dp_shard")

    @property
    def non_dp_dim_names(self):
        # the dimensions whose ranks all get the same batch
        return self._enabled("tp", "cp", "sp")

    @property
    def dp_shard_cp_dim_names(self):
        # flattened into the joint mesh FSDP shards the model across
        return self._enabled("dp_shard", "cp")

    @property
    def dp_cp_dim_names(self):
        # the dimensions the loss is averaged across
        return self._enabled("dp_replicate", "dp_shard", "cp")

    @property
    def fsdp_dim_names(self):
        return self._enabled("dp_replicate") + ["dp_shard_cp"]

    @property
    def total_size(self):
        return self.data_parallel_size * self.non_data_parallel_size

    @property
    def non_data_parallel_size(self):
        return self.tp_size * self.cp_size * self.sp_size

    @property
    def data_parallel_size(self):
        return self.dp_replicate_size * self.dp_shard_size

    @property
    def dp_replicate_enabled(self):
        return self.dp_replicate_size > 1

    @property
    def dp_shard_enabled(self):
        return self.dp_shard_size > 1

    @property
    def tp_enabled(self):
        return self.tp_size > 1

    @property
    def cp_enabled(self):
        return self.cp_size > 1

    @property
    def sp_enabled(self):
        return self.sp_size > 1

    @property
    def active_mesh_dims(self):
        return self.dp_dim_names + self.non_dp_dim_names

    def build_device_mesh(self, device_type: str):
        # Also creates the joint meshes "dp", "dp_shard_cp" and "dp_cp". None when no dimension is
        # enabled, and with DeepSpeed sequence parallelism, where DeepSpeed makes its own groups.
        if self.sp_backend == "deepspeed" and self.sp_size > 1:
            return None

        from torch.distributed.device_mesh import init_device_mesh

        mesh = self._get_mesh()
        if len(mesh) == 0:
            return None
        mesh_dim_names, mesh_shape = mesh
        device_mesh = init_device_mesh(device_type, mesh_shape, mesh_dim_names=mesh_dim_names)
        for joint_name, dim_names in (
            ("dp", self.dp_dim_names),
            ("dp_shard_cp", self.dp_shard_cp_dim_names),
            ("dp_cp", self.dp_cp_dim_names),
        ):
            if dim_names:
                device_mesh[dim_names]._flatten(joint_name)

        return device_mesh

    def get_device_mesh(self, device_type: Optional[str] = None):
        if self.device_mesh is None:
            if device_type is None:
                raise ValueError("You need to pass a device_type e.g cuda to build the device mesh")
            self.device_mesh = self.build_device_mesh(device_type)
        elif device_type is not None and self.device_mesh.device_type != device_type:
            raise ValueError(
                f"The device_mesh is already created with device type {self.device_mesh.device_type}. However, you are trying to get a device mesh with device_type {device_type}. Please check if you correctly initialized your device_mesh"
            )
        return self.device_mesh

    def _get_mesh(self) -> tuple[tuple[int, ...], tuple[str, ...]]:
        # (dimension names, sizes) of the enabled dimensions, or () when there is none
        names = sorted(self.active_mesh_dims, key=_MESH_ORDER.index)
        return tuple(zip(*((name, self._sizes[name]) for name in names)))

    def __post_init__(self):
        for name in ("dp_replicate", "dp_shard", "tp", "cp", "sp"):
            if self._size(name) is None:
                setattr(self, f"{name}_size", int(os.environ.get(f"PARALLELISM_CONFIG_{name.upper()}_SIZE", "1")))
        if self.cp_backend is None:
            self.cp_backend = os.environ.get("PARALLELISM_CONFIG_CP_BACKEND", "torch")
        if self.sp_backend is None:
            self.sp_backend = os.environ.get("PARALLELISM_CONFIG_SP_BACKEND", "deepspeed")

        if self.tp_size > 1 and self.tp_handler is None:
            self.tp_handler = TorchTensorParallelConfig()

        if self.cp_size > 1:
            if self.cp_handler is None:
                self.cp_handler = TorchContextParallelConfig()
            else:
                handler_class = {"torch": TorchContextParallelConfig}[self.cp_backend]
                if not isinstance(self.cp_handler, handler_class):
                    raise ValueError(
                        f"ParallelismConfig's cp_backend={self.cp_backend} requires {handler_class}, but cp_handler was set to {type(self.cp_handler)}"
                    )

        if self.sp_size > 1 and self.sp_handler is None:
            self.sp_handler = DeepSpeedSequenceParallelConfig()

        for name, backends in (
            ("dp_replicate", None),
            ("dp_shard", None),
            ("tp", None),
            ("cp", ["torch"]),
            ("sp", ["deepspeed"]),
        ):
            if self._size(name) < 1:
                raise ValueError(f"{name}_size must be at least 1, but got {self._size(name)}")
            if backends and getattr(self, f"{name}_backend") not in backends:
                raise ValueError(
                    f"{name}_backend must be one of {backends}, but got {getattr(self, f'{name}_backend')}"
                )

        if self.cp_size > 1 and self.sp_size > 1:
            raise ValueError(
                "Context Parallelism (CP) and Sequence Parallelism (SP) are mutually exclusive. "
                f"Got cp_size={self.cp_size} and sp_size={self.sp_size}. "
                "Please set either cp_size=1 or sp_size=1."
            )

        if self.cp_size > 1 and self.dp_replicate_size > 1 and self.dp_shard_size == 1:
            raise ValueError(
                "Context parallelism (cp_size > 1) cannot be used with pure data parallelism (dp_replicate_size > 1 and dp_shard_size == 1). "
                "Please set dp_shard_size > 1 and dp_replicate_size == 1 to compose FSDP + CP for 2D parallel, "
                "or set dp_replicate_size == 1 and dp_shard_size > 1 to compose HSDP + CP for 3D parallel."
            )
        self._sizes = {name: self._size(name) for name in ("dp_replicate", "dp_shard", "tp", "cp", "sp")}

    def _set_size(self, parallelism: str, size: int):
        assert parallelism in self._sizes.keys(), f"Parallelism must be one of {self._sizes.keys()}"
        self._sizes[parallelism] = size
        setattr(self, f"{parallelism}_size", size)

    def _validate_accelerator(self, accelerator: "Accelerator"):
        if not accelerator.multi_device and self.total_size == 1:
            return

        # DDP needs a data parallel dimension over all the processes.
        if self.total_size == 1:
            self._set_size("dp_replicate", accelerator.num_processes)

        # DeepSpeed makes the sequence parallel groups itself, across nodes, so the sizes need not multiply
        # to the number of processes.
        deepspeed_sp = self.sp_backend == "deepspeed" and self.sp_size > 1
        if not deepspeed_sp and self.total_size != accelerator.num_processes:
            raise ValueError(
                f"ParallelismConfig total_size ({self.total_size}) does not match "
                f"num_processes ({accelerator.num_processes}). Please adjust dp_replicate_size/ "
                f"dp_shard_size/tp_size/cp_size/sp_size."
            )

        # Without one of them the joint `dp_shard_cp` dimension FSDP shards across does not exist.
        if accelerator.is_fsdp2 and not self.dp_shard_enabled and not self.cp_enabled:
            raise ValueError(
                "FSDP is enabled but the parallelism config has no dimension for FSDP to shard across (both "
                "`dp_shard_size` and `cp_size` are 1). This usually means a model that is already parallelized "
                "another way -- e.g. loaded with `DistributedConfig(tp_size=N)` or `enable_expert_parallel=True`, "
                "which makes the whole world size tensor/expert parallel -- was launched under an FSDP config. "
                "Either launch it without the FSDP config, or leave ranks for FSDP to use by lowering `tp_size`."
            )

        if self.total_size > 1 and not (
            accelerator.is_fsdp2
            or accelerator.multi_device
            or accelerator.distributed_type == DistributedType.DEEPSPEED
        ):
            raise ValueError(
                f"ParallelismConfig is only compatible DistributedType.FSDP (version 2) or DistributedType.Multi{{Device}} or DistributedType.DEEPSPEED, but got {accelerator.distributed_type}."
            )

        ignored_handlers = [
            f"ParallelismConfig.{name}_handler is set, but {name}_size is set to 1. This handler will be ignored."
            for name, size in self._sizes.items()
            if size == 1 and getattr(self, f"{name}_handler", None) is not None
        ]
        if ignored_handlers and accelerator.is_main_process:
            warnings.warn(
                "ParallelismConfig has the following warnings:\n" + "\n".join(ignored_handlers),
                UserWarning,
            )
