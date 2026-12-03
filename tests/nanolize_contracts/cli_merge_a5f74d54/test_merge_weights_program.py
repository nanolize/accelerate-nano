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

"""Tests of the program src/accelerate/commands/merge.py (``accelerate merge-weights``).

The program is run as a user runs it: with a command line, inside the test functions. The sharded
checkpoints it merges are written with torch's distributed checkpoint format on the processor, so
that no device is needed: every tensor is cut into row shards that lie in files of their own.
"""

import os
import pathlib
import runpy
import sys
import warnings

import pytest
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
    """Run the program with a command line; returns the code it exits with (None: it returned)."""
    saved = sys.argv
    sys.argv = ["merge.py"] + [str(argument) for argument in arguments]
    try:
        runpy.run_path(program_path(), run_name="__main__")
    except SystemExit as stop:
        return stop.code
    finally:
        sys.argv = saved
    return None


class RowShardPlanner(DefaultSavePlanner):
    """Writes every tensor of two or more rows as two shards, cut after its first row."""

    def create_local_plan(self):
        items = []
        for name, tensor in self.state_dict.items():
            size = tensor.size()
            rest = list(size[1:])
            cuts = [(0, 1), (1, size[0] - 1)] if len(size) > 0 and size[0] > 1 else None
            if cuts is None:
                offsets = torch.Size([0] * len(size))
                items.append(
                    WriteItem(
                        index=MetadataIndex(name, offsets),
                        type=WriteItemType.TENSOR,
                        tensor_data=TensorWriteData(
                            chunk=ChunkStorageMetadata(offsets=offsets, sizes=size),
                            properties=TensorProperties.create_from_tensor(tensor),
                            size=size,
                        ),
                    )
                )
                continue
            for start, rows in cuts:
                offsets = torch.Size([start] + [0] * len(rest))
                items.append(
                    WriteItem(
                        index=MetadataIndex(name, offsets),
                        type=WriteItemType.SHARD,
                        tensor_data=TensorWriteData(
                            chunk=ChunkStorageMetadata(offsets=offsets, sizes=torch.Size([rows] + rest)),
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
        if len(chunk.offsets) == 0:
            return tensor
        return tensor[chunk.offsets[0] : chunk.offsets[0] + chunk.sizes[0]].clone()


def tiny_weights():
    return {
        "linear1.weight": torch.arange(12, dtype=torch.float32).reshape(4, 3),
        "linear1.bias": torch.tensor([1.5, -2.0, 0.25, 8.0]),
        "linear2.weight": torch.tensor([[0.5, -0.5, 4.0, -7.0]]),
        "steps": torch.tensor([3, 5, 7], dtype=torch.int64),
    }


def write_sharded_checkpoint(directory, state_dict):
    """Write state_dict as a sharded checkpoint, one file a shard; returns the names of the files."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dist_cp.save(
            state_dict,
            storage_writer=dist_cp.FileSystemWriter(str(directory), single_file_per_rank=False),
            planner=RowShardPlanner(),
            no_dist=True,
        )
    return sorted(os.listdir(directory))


def as_lists(state_dict):
    return {name: (str(tensor.dtype), tensor.tolist()) for name, tensor in state_dict.items()}


EXPECTED = {
    "linear1.weight": ("torch.float32", [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0], [9.0, 10.0, 11.0]]),
    "linear1.bias": ("torch.float32", [1.5, -2.0, 0.25, 8.0]),
    "linear2.weight": ("torch.float32", [[0.5, -0.5, 4.0, -7.0]]),
    "steps": ("torch.int64", [3, 5, 7]),
}


def test_merges_shards_of_a_model_checkpoint_into_one_safetensors_file(tmp_path):
    checkpoint = tmp_path / "pytorch_model_fsdp_0"
    files = write_sharded_checkpoint(checkpoint, {"model": tiny_weights()})
    # The input really is sharded: a metadata file and more shard files than there are tensors.
    assert ".metadata" in files
    assert len(files) == 8
    output = tmp_path / "merged"
    output.mkdir()

    assert run_program(checkpoint, output) is None

    assert sorted(os.listdir(output)) == ["model.safetensors"]
    # The single enclosing key ("model") of an FSDP model checkpoint is taken off.
    assert as_lists(load_file(str(output / "model.safetensors"))) == EXPECTED
    # Without --remove_checkpoint_dir the shards are left as they were.
    assert sorted(os.listdir(checkpoint)) == files


def test_checkpoint_with_several_top_level_keys_keeps_its_names(tmp_path):
    checkpoint = tmp_path / "shards"
    write_sharded_checkpoint(checkpoint, tiny_weights())
    output = tmp_path / "merged"

    assert run_program(checkpoint, output) is None

    assert as_lists(load_file(str(output / "model.safetensors"))) == EXPECTED


def test_checkpoint_with_two_enclosing_keys_keeps_both_groups_in_the_torch_file(tmp_path):
    checkpoint = tmp_path / "shards"
    write_sharded_checkpoint(
        checkpoint,
        {
            "encoder": {"weight": torch.tensor([[1.0, 2.0], [3.0, 4.0]])},
            "decoder": {"weight": torch.tensor([[5.0], [6.0], [7.0]])},
        },
    )
    output = tmp_path / "merged"

    assert run_program(checkpoint, output, "--unsafe_serialization") is None

    merged = torch.load(str(output / "pytorch_model.bin"), weights_only=True)
    assert sorted(merged) == ["decoder", "encoder"]
    assert as_lists(merged["encoder"]) == {"weight": ("torch.float32", [[1.0, 2.0], [3.0, 4.0]])}
    assert as_lists(merged["decoder"]) == {"weight": ("torch.float32", [[5.0], [6.0], [7.0]])}


def test_output_directory_is_created_when_missing(tmp_path):
    checkpoint = tmp_path / "shards"
    write_sharded_checkpoint(checkpoint, {"model": tiny_weights()})
    output = tmp_path / "not_there_yet"
    assert not output.exists()

    assert run_program(checkpoint, output) is None

    assert output.is_dir()
    assert sorted(os.listdir(output)) == ["model.safetensors"]


def test_unsafe_serialization_writes_a_torch_file_instead(tmp_path):
    checkpoint = tmp_path / "shards"
    files = write_sharded_checkpoint(checkpoint, {"model": tiny_weights()})
    output = tmp_path / "merged"

    assert run_program(checkpoint, output, "--unsafe_serialization") is None

    assert sorted(os.listdir(output)) == ["pytorch_model.bin"]
    merged = torch.load(str(output / "pytorch_model.bin"), weights_only=True)
    assert as_lists(merged) == EXPECTED
    assert sorted(os.listdir(checkpoint)) == files


def test_remove_checkpoint_dir_deletes_the_shards_after_merging(tmp_path):
    checkpoint = tmp_path / "shards"
    write_sharded_checkpoint(checkpoint, {"model": tiny_weights()})
    output = tmp_path / "merged"

    assert run_program(checkpoint, output, "--remove_checkpoint_dir") is None

    assert not checkpoint.exists()
    assert sorted(os.listdir(tmp_path)) == ["merged"]
    assert as_lists(load_file(str(output / "model.safetensors"))) == EXPECTED


def test_both_options_together_and_options_before_the_paths(tmp_path):
    checkpoint = tmp_path / "shards"
    write_sharded_checkpoint(checkpoint, {"model": tiny_weights()})
    output = tmp_path / "merged"

    assert run_program("--remove_checkpoint_dir", "--unsafe_serialization", checkpoint, output) is None

    assert not checkpoint.exists()
    assert sorted(os.listdir(output)) == ["pytorch_model.bin"]
    assert as_lists(torch.load(str(output / "pytorch_model.bin"), weights_only=True)) == EXPECTED


def test_merging_twice_into_one_directory_rewrites_the_file_and_adds_the_other_format(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    write_sharded_checkpoint(first, {"model": tiny_weights()})
    write_sharded_checkpoint(second, {"model": {"linear1.bias": torch.tensor([9.0, 8.0])}})
    output = tmp_path / "merged"

    assert run_program(first, output) is None
    assert as_lists(load_file(str(output / "model.safetensors"))) == EXPECTED

    # A second merge into the same directory replaces the merged file.
    assert run_program(second, output) is None
    assert sorted(os.listdir(output)) == ["model.safetensors"]
    assert as_lists(load_file(str(output / "model.safetensors"))) == {"linear1.bias": ("torch.float32", [9.0, 8.0])}

    # The other format is written beside it and leaves it alone.
    assert run_program(first, output, "--unsafe_serialization") is None
    assert sorted(os.listdir(output)) == ["model.safetensors", "pytorch_model.bin"]
    assert as_lists(torch.load(str(output / "pytorch_model.bin"), weights_only=True)) == EXPECTED
    assert as_lists(load_file(str(output / "model.safetensors"))) == {"linear1.bias": ("torch.float32", [9.0, 8.0])}


def test_merge_after_the_checkpoint_was_removed_is_refused(tmp_path):
    checkpoint = tmp_path / "shards"
    write_sharded_checkpoint(checkpoint, {"model": tiny_weights()})
    output = tmp_path / "merged"
    again = tmp_path / "again"

    assert run_program(checkpoint, output, "--remove_checkpoint_dir") is None
    with pytest.raises(ValueError) as refusal:
        run_program(checkpoint, again)

    assert str(refusal.value) == f"Tried to load from {checkpoint} but couldn't find a valid metadata file."
    assert not again.exists()
    assert sorted(os.listdir(output)) == ["model.safetensors"]


def test_missing_checkpoint_directory_is_refused_and_nothing_is_written(tmp_path):
    missing = tmp_path / "no_such_checkpoint"
    output = tmp_path / "merged"

    with pytest.raises(ValueError) as refusal:
        run_program(missing, output, "--remove_checkpoint_dir")

    assert str(refusal.value) == f"Tried to load from {missing} but couldn't find a valid metadata file."
    assert sorted(os.listdir(tmp_path)) == []


def test_missing_arguments_exit_with_usage_error(tmp_path, capsys):
    assert run_program() == 2
    message = capsys.readouterr()
    assert message.out == ""
    assert "the following arguments are required: checkpoint_directory, output_path" in message.err

    # One path alone is not enough either, and nothing is merged.
    checkpoint = tmp_path / "shards"
    files = write_sharded_checkpoint(checkpoint, {"model": tiny_weights()})
    assert run_program(checkpoint) == 2
    message = capsys.readouterr()
    assert "the following arguments are required: output_path" in message.err
    assert sorted(os.listdir(tmp_path)) == ["shards"]
    assert sorted(os.listdir(checkpoint)) == files


def test_unknown_option_exits_with_usage_error(tmp_path, capsys):
    checkpoint = tmp_path / "shards"
    write_sharded_checkpoint(checkpoint, {"model": tiny_weights()})
    output = tmp_path / "merged"

    assert run_program(checkpoint, output, "--no_such_option") == 2

    assert "unrecognized arguments: --no_such_option" in capsys.readouterr().err
    assert not output.exists()
    assert checkpoint.exists()


def test_help_names_the_paths_and_both_options(capsys):
    assert run_program("--help") == 0

    shown = capsys.readouterr()
    assert shown.err == ""
    for name in ("checkpoint_directory", "output_path", "--unsafe_serialization", "--remove_checkpoint_dir"):
        assert name in shown.out
