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

"""Edge inputs of the program src/accelerate/commands/merge.py, run with a command line.

Every checkpoint is written on the processor in torch's distributed checkpoint format, each tensor
of two or more rows cut into two shards that lie in files of their own.
"""

import contextlib
import io
import os
import pathlib
import runpy
import sys
import warnings

import torch
import torch.distributed.checkpoint as dist_cp
from safetensors.torch import load_file
from torch.distributed.checkpoint.default_planner import DefaultSavePlanner
from torch.distributed.checkpoint.metadata import ChunkStorageMetadata, MetadataIndex, TensorProperties
from torch.distributed.checkpoint.planner import SavePlan, TensorWriteData, WriteItem, WriteItemType


PROGRAM = "src/accelerate/commands/merge.py"


def program_path():
    if os.path.exists(PROGRAM):
        return PROGRAM
    return str(pathlib.Path(__file__).resolve().parents[3] / PROGRAM)


def run_program(*arguments):
    saved = sys.argv
    sys.argv = ["merge.py"] + [str(argument) for argument in arguments]
    try:
        runpy.run_path(program_path(), run_name="__main__")
    finally:
        sys.argv = saved


def exit_code_of(*arguments):
    """The code the program exits with, without the usage message, which names the paths it was given."""
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            run_program(*arguments)
    except SystemExit as stop:
        return stop.code
    return "no exit"


class RowShardPlanner(DefaultSavePlanner):
    def create_local_plan(self):
        items = []
        for name, tensor in self.state_dict.items():
            size = tensor.size()
            rest = list(size[1:])
            if len(size) > 0 and size[0] > 1:
                cuts = [(WriteItemType.SHARD, 0, 1), (WriteItemType.SHARD, 1, size[0] - 1)]
            else:
                cuts = [(WriteItemType.TENSOR, 0, None)]
            for kind, start, rows in cuts:
                if rows is None:
                    offsets = torch.Size([0] * len(size))
                    sizes = size
                else:
                    offsets = torch.Size([start] + [0] * len(rest))
                    sizes = torch.Size([rows] + rest)
                items.append(
                    WriteItem(
                        index=MetadataIndex(name, offsets),
                        type=kind,
                        tensor_data=TensorWriteData(
                            chunk=ChunkStorageMetadata(offsets=offsets, sizes=sizes),
                            properties=TensorProperties.create_from_tensor(tensor),
                            size=size,
                        ),
                    )
                )
        self.plan = SavePlan(items, planner_data=self.mappings)
        return self.plan

    def resolve_data(self, write_item):
        tensor = self.state_dict[write_item.index.fqn]
        chunk = write_item.tensor_data.chunk
        if write_item.type == WriteItemType.TENSOR:
            return tensor
        return tensor[chunk.offsets[0] : chunk.offsets[0] + chunk.sizes[0]].clone()


def tiny_weights():
    return {
        "linear1.weight": torch.arange(12, dtype=torch.float32).reshape(4, 3),
        "linear1.bias": torch.tensor([1.5, -2.0, 0.25, 8.0]),
        "linear2.weight": torch.tensor([[0.5, -0.5, 4.0, -7.0]]),
    }


def write_sharded_checkpoint(directory, state_dict):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dist_cp.save(
            state_dict,
            storage_writer=dist_cp.FileSystemWriter(str(directory), single_file_per_rank=False),
            planner=RowShardPlanner(),
            no_dist=True,
        )


def as_lists(state_dict):
    return {name: [str(state_dict[name].dtype), state_dict[name].tolist()] for name in sorted(state_dict)}


def listing(directory):
    return sorted(os.listdir(directory)) if os.path.isdir(directory) else None


def scenario_hyphenated_option_names(tmp_path):
    checkpoint = tmp_path / "shards"
    write_sharded_checkpoint(checkpoint, {"model": tiny_weights()})
    run_program(checkpoint, tmp_path / "merged", "--unsafe-serialization", "--remove-checkpoint-dir")
    return [listing(tmp_path), listing(tmp_path / "merged")]


def scenario_each_option_given_twice(tmp_path):
    checkpoint = tmp_path / "shards"
    write_sharded_checkpoint(checkpoint, {"model": tiny_weights()})
    run_program(
        "--unsafe_serialization",
        "--remove_checkpoint_dir",
        checkpoint,
        tmp_path / "merged",
        "--remove_checkpoint_dir",
        "--unsafe_serialization",
    )
    return [listing(tmp_path), listing(tmp_path / "merged")]


def scenario_option_between_the_two_paths(tmp_path):
    checkpoint = tmp_path / "shards"
    write_sharded_checkpoint(checkpoint, {"model": tiny_weights()})
    run_program(checkpoint, "--unsafe_serialization", tmp_path / "merged")
    return [listing(tmp_path), listing(tmp_path / "merged")]


def scenario_option_given_a_value(tmp_path):
    checkpoint = tmp_path / "shards"
    write_sharded_checkpoint(checkpoint, {"model": tiny_weights()})
    code = exit_code_of(checkpoint, tmp_path / "merged", "--remove_checkpoint_dir=yes")
    return [code, listing(tmp_path)]


def scenario_three_paths(tmp_path):
    checkpoint = tmp_path / "shards"
    write_sharded_checkpoint(checkpoint, {"model": tiny_weights()})
    code = exit_code_of(checkpoint, tmp_path / "merged", tmp_path / "third")
    return [code, listing(tmp_path)]


def scenario_mixed_dtypes_and_shapes(tmp_path):
    checkpoint = tmp_path / "shards"
    write_sharded_checkpoint(
        checkpoint,
        {
            "model": {
                "half": torch.tensor([[0.5, 1.5], [2.5, -3.5], [4.0, 8.0]], dtype=torch.float16),
                "double": torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64),
                "count": torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
                "flag": torch.tensor([True, False, True]),
                "scalar": torch.tensor(7.0),
                "cube": torch.arange(24, dtype=torch.float32).reshape(3, 2, 4),
                "one": torch.tensor([42], dtype=torch.int64),
            }
        },
    )
    run_program(checkpoint, tmp_path / "merged")
    merged = load_file(str(tmp_path / "merged" / "model.safetensors"))
    return [as_lists(merged), {name: list(merged[name].shape) for name in sorted(merged)}]


def scenario_mixed_dtypes_unsafe_serialization(tmp_path):
    checkpoint = tmp_path / "shards"
    write_sharded_checkpoint(
        checkpoint,
        {
            "model": {
                "half": torch.tensor([[0.5, 1.5], [2.5, -3.5], [4.0, 8.0]], dtype=torch.float16),
                "count": torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
                "flag": torch.tensor([True, False, True]),
                "scalar": torch.tensor(7.0),
            }
        },
    )
    run_program(checkpoint, tmp_path / "merged", "--unsafe_serialization")
    merged = torch.load(str(tmp_path / "merged" / "pytorch_model.bin"), weights_only=True)
    return as_lists(merged)


def scenario_enclosing_key_other_than_model(tmp_path):
    checkpoint = tmp_path / "shards"
    write_sharded_checkpoint(checkpoint, {"anything": tiny_weights()})
    run_program(checkpoint, tmp_path / "merged")
    return as_lists(load_file(str(tmp_path / "merged" / "model.safetensors")))


def scenario_dotted_names_under_enclosing_key(tmp_path):
    checkpoint = tmp_path / "shards"
    write_sharded_checkpoint(
        checkpoint,
        {"model": {"block.0.weight": torch.tensor([[1.0], [2.0]]), "block.1.weight": torch.tensor([[3.0], [4.0]])}},
    )
    run_program(checkpoint, tmp_path / "merged")
    return as_lists(load_file(str(tmp_path / "merged" / "model.safetensors")))


def scenario_output_path_is_the_checkpoint_parent(tmp_path):
    checkpoint = tmp_path / "pytorch_model_fsdp_0"
    write_sharded_checkpoint(checkpoint, {"model": tiny_weights()})
    run_program(checkpoint, tmp_path)
    return [listing(tmp_path), as_lists(load_file(str(tmp_path / "model.safetensors")))]


def scenario_output_path_is_the_checkpoint_directory(tmp_path):
    checkpoint = tmp_path / "shards"
    write_sharded_checkpoint(checkpoint, {"model": tiny_weights()})
    before = listing(checkpoint)
    run_program(checkpoint, checkpoint)
    added = [name for name in listing(checkpoint) if name not in before]
    return [added, as_lists(load_file(str(checkpoint / "model.safetensors")))]


def scenario_output_in_checkpoint_directory_that_is_removed(tmp_path):
    checkpoint = tmp_path / "shards"
    write_sharded_checkpoint(checkpoint, {"model": tiny_weights()})
    run_program(checkpoint, checkpoint, "--remove_checkpoint_dir")
    return listing(tmp_path)


def scenario_output_path_with_trailing_separator(tmp_path):
    checkpoint = tmp_path / "shards"
    write_sharded_checkpoint(checkpoint, {"model": tiny_weights()})
    run_program(str(checkpoint) + "/", str(tmp_path / "merged") + "/", "--remove_checkpoint_dir")
    return [listing(tmp_path), listing(tmp_path / "merged")]


def scenario_output_parent_directory_missing(tmp_path):
    checkpoint = tmp_path / "shards"
    write_sharded_checkpoint(checkpoint, {"model": tiny_weights()})
    try:
        run_program(checkpoint, tmp_path / "missing" / "merged", "--remove_checkpoint_dir")
    except OSError as error:
        return [type(error).__name__, listing(tmp_path), len(listing(checkpoint))]
    return ["no error", listing(tmp_path)]


def scenario_output_path_is_an_existing_file(tmp_path):
    checkpoint = tmp_path / "shards"
    write_sharded_checkpoint(checkpoint, {"model": tiny_weights()})
    taken = tmp_path / "taken"
    taken.write_text("occupied", encoding="utf-8")
    try:
        run_program(checkpoint, taken, "--remove_checkpoint_dir")
    except OSError as error:
        return [type(error).__name__, listing(tmp_path), taken.read_text(encoding="utf-8")]
    return ["no error", listing(tmp_path)]


def scenario_missing_checkpoint_directory_message(tmp_path):
    try:
        run_program(tmp_path / "gone", tmp_path / "merged")
    except ValueError as error:
        return [str(error).replace(str(tmp_path), "TMP"), listing(tmp_path)]
    return ["no error", listing(tmp_path)]


def scenario_missing_checkpoint_directory_unsafe_serialization(tmp_path):
    try:
        run_program(tmp_path / "gone" / "pytorch_model_fsdp_0", tmp_path / "merged", "--unsafe_serialization")
    except ValueError as error:
        return [str(error).replace(str(tmp_path), "TMP"), listing(tmp_path)]
    return ["no error", listing(tmp_path)]


def scenario_same_checkpoint_merged_twice(tmp_path):
    checkpoint = tmp_path / "shards"
    write_sharded_checkpoint(checkpoint, {"model": tiny_weights()})
    run_program(checkpoint, tmp_path / "merged")
    first = as_lists(load_file(str(tmp_path / "merged" / "model.safetensors")))
    run_program(checkpoint, tmp_path / "merged")
    second = as_lists(load_file(str(tmp_path / "merged" / "model.safetensors")))
    return [first == second, listing(tmp_path / "merged"), second]


def scenario_remove_then_merge_same_checkpoint_again(tmp_path):
    checkpoint = tmp_path / "shards"
    write_sharded_checkpoint(checkpoint, {"model": tiny_weights()})
    run_program(checkpoint, tmp_path / "merged", "--remove_checkpoint_dir")
    try:
        run_program(checkpoint, tmp_path / "merged", "--remove_checkpoint_dir")
    except ValueError as error:
        return [str(error).replace(str(tmp_path), "TMP"), listing(tmp_path), listing(tmp_path / "merged")]
    return ["no error", listing(tmp_path)]


def scenario_existing_files_in_output_directory_are_kept(tmp_path):
    checkpoint = tmp_path / "shards"
    write_sharded_checkpoint(checkpoint, {"model": tiny_weights()})
    output = tmp_path / "merged"
    output.mkdir()
    (output / "notes.txt").write_text("keep me", encoding="utf-8")
    (output / "pytorch_model.bin").write_bytes(b"old")
    run_program(checkpoint, output)
    return [
        listing(output),
        (output / "notes.txt").read_text(encoding="utf-8"),
        (output / "pytorch_model.bin").read_bytes(),
    ]
