# Copyright 2025 The HuggingFace Team. All rights reserved.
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
import enum
import json

import pytest
import yaml

from accelerate.commands.config.config_args import BaseConfig, ClusterConfig, SageMakerConfig, load_config_from_file
from accelerate.utils import ComputeEnvironment, DistributedType


CLUSTER_DEFAULT_DICT = {
    "compute_environment": "LOCAL_MACHINE",
    "distributed_type": "NO",
    "mixed_precision": "fp16",
    "use_cpu": False,
    "debug": False,
    "num_processes": -1,
    "machine_rank": 0,
    "num_machines": 1,
    "rdzv_backend": "static",
    "same_network": False,
    "main_training_function": "main",
    "enable_cpu_affinity": False,
    "downcast_bf16": False,
    "tpu_use_cluster": False,
    "tpu_use_sudo": False,
}

SAGEMAKER_DEFAULT_DICT = {
    "compute_environment": "AMAZON_SAGEMAKER",
    "distributed_type": "DATA_PARALLEL",
    "mixed_precision": "no",
    "use_cpu": False,
    "debug": False,
    "ec2_instance_type": "ml.p3.2xlarge",
    "iam_role_name": "my_role",
    "region": "us-east-1",
    "num_machines": 1,
    "gpu_ids": "all",
    "base_job_name": "accelerate-sagemaker-1",
    "pytorch_version": "1.10.2",
    "transformers_version": "4.17.0",
    "py_version": "py38",
    "enable_cpu_affinity": False,
}


def make_base(**overrides):
    kwargs = {
        "compute_environment": "LOCAL_MACHINE",
        "distributed_type": "NO",
        "mixed_precision": "fp16",
        "use_cpu": False,
        "debug": False,
    }
    kwargs.update(overrides)
    return BaseConfig(**kwargs)


def make_cluster(**overrides):
    kwargs = {
        "compute_environment": "LOCAL_MACHINE",
        "distributed_type": "NO",
        "mixed_precision": "fp16",
        "use_cpu": False,
        "debug": False,
    }
    kwargs.update(overrides)
    return ClusterConfig(**kwargs)


def make_sagemaker(**overrides):
    kwargs = {
        "compute_environment": "AMAZON_SAGEMAKER",
        "distributed_type": "DATA_PARALLEL",
        "mixed_precision": "no",
        "use_cpu": False,
        "debug": False,
        "ec2_instance_type": "ml.p3.2xlarge",
        "iam_role_name": "my_role",
    }
    kwargs.update(overrides)
    return SageMakerConfig(**kwargs)


def read_lines(path):
    with open(path, encoding="utf-8", newline="") as f:
        return f.read().splitlines()


def write_text(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return str(path)


# --- BaseConfig -------------------------------------------------------------------------------------------------


def test_base_config_turns_strings_into_enum_members():
    config = make_base()
    assert isinstance(config.compute_environment, ComputeEnvironment)
    assert config.compute_environment == ComputeEnvironment.LOCAL_MACHINE
    assert isinstance(config.distributed_type, DistributedType)
    assert config.distributed_type == DistributedType.NO
    assert config.mixed_precision == "fp16"
    assert config.use_cpu is False
    assert config.debug is False


def test_base_config_keeps_enum_members_it_is_given():
    config = make_base(
        compute_environment=ComputeEnvironment.LOCAL_MACHINE, distributed_type=DistributedType.MULTI_GPU, debug=True
    )
    assert config.compute_environment == ComputeEnvironment.LOCAL_MACHINE
    assert config.distributed_type == DistributedType.MULTI_GPU
    assert config.debug is True


def test_base_config_rejects_unknown_compute_environment():
    with pytest.raises(ValueError):
        make_base(compute_environment="SOMEWHERE_ELSE")


def test_base_config_rejects_unknown_distributed_type():
    with pytest.raises(ValueError):
        make_base(distributed_type="NOT_A_TYPE")


def test_base_config_distributed_type_follows_compute_environment():
    # `DATA_PARALLEL` is a SageMaker distributed type and `MULTI_GPU` a local one: each is accepted in its own
    # compute environment and refused in the other.
    sagemaker = make_base(compute_environment="AMAZON_SAGEMAKER", distributed_type="DATA_PARALLEL")
    assert sagemaker.compute_environment == ComputeEnvironment.AMAZON_SAGEMAKER
    assert sagemaker.distributed_type == "DATA_PARALLEL"
    assert not isinstance(sagemaker.distributed_type, DistributedType)
    local = make_base(compute_environment="LOCAL_MACHINE", distributed_type="MULTI_GPU")
    assert local.distributed_type == DistributedType.MULTI_GPU

    with pytest.raises(ValueError):
        make_base(compute_environment="AMAZON_SAGEMAKER", distributed_type="MULTI_GPU")
    with pytest.raises(ValueError):
        make_base(compute_environment="LOCAL_MACHINE", distributed_type="DATA_PARALLEL")


def test_base_config_to_dict_gives_plain_values():
    result = make_base().to_dict()
    assert result == {
        "compute_environment": "LOCAL_MACHINE",
        "distributed_type": "NO",
        "mixed_precision": "fp16",
        "use_cpu": False,
        "debug": False,
    }
    assert not any(isinstance(value, enum.Enum) for value in result.values())
    # Enum members would not survive a YAML dump with the safe dumper.
    assert yaml.safe_load(yaml.safe_dump(result)) == result


def test_base_config_post_init_called_again_changes_nothing():
    config = make_base(distributed_type="MULTI_CPU", use_cpu=True)
    assert config.__post_init__() is None
    assert config == make_base(distributed_type="MULTI_CPU", use_cpu=True)
    assert config.distributed_type == DistributedType.MULTI_CPU


# --- BaseConfig.process_config ----------------------------------------------------------------------------------


def test_process_config_fills_defaults_for_smallest_config():
    result = BaseConfig.process_config({"distributed_type": "NO"})
    assert result == {
        "distributed_type": "NO",
        "compute_environment": ComputeEnvironment.LOCAL_MACHINE,
        "num_processes": 1,
        "mixed_precision": None,
        "use_cpu": False,
        "debug": False,
        "enable_cpu_affinity": False,
    }


def test_process_config_sets_num_processes_only_without_distribution():
    result = BaseConfig.process_config({"distributed_type": "MULTI_GPU"})
    assert "num_processes" not in result
    assert result == {
        "distributed_type": "MULTI_GPU",
        "compute_environment": ComputeEnvironment.LOCAL_MACHINE,
        "mixed_precision": None,
        "use_cpu": False,
        "debug": False,
        "enable_cpu_affinity": False,
    }
    kept = BaseConfig.process_config({"distributed_type": "NO", "num_processes": 3})
    assert kept["num_processes"] == 3


def test_process_config_converts_old_fp16_flag():
    enabled = BaseConfig.process_config({"distributed_type": "NO", "fp16": True})
    assert enabled["mixed_precision"] == "fp16"
    assert "fp16" not in enabled

    disabled = BaseConfig.process_config({"distributed_type": "NO", "fp16": False})
    assert disabled["mixed_precision"] is None
    assert "fp16" not in disabled

    explicit = BaseConfig.process_config({"distributed_type": "NO", "fp16": True, "mixed_precision": "bf16"})
    assert explicit["mixed_precision"] == "bf16"
    assert "fp16" not in explicit


def test_process_config_converts_old_dynamo_backend():
    disabled = BaseConfig.process_config({"distributed_type": "NO", "dynamo_backend": "NO"})
    assert disabled["dynamo_config"] == {}
    assert "dynamo_backend" not in disabled

    enabled = BaseConfig.process_config({"distributed_type": "NO", "dynamo_backend": "INDUCTOR"})
    assert enabled["dynamo_config"] == {"dynamo_backend": "INDUCTOR"}
    assert "dynamo_backend" not in enabled

    absent = BaseConfig.process_config({"distributed_type": "NO"})
    assert "dynamo_config" not in absent


def test_process_config_keeps_values_that_are_given():
    given = {
        "compute_environment": "AMAZON_SAGEMAKER",
        "distributed_type": "DATA_PARALLEL",
        "mixed_precision": "bf16",
        "use_cpu": True,
        "debug": True,
        "enable_cpu_affinity": True,
        "num_processes": 4,
    }
    assert BaseConfig.process_config(dict(given)) == given


def test_process_config_requires_distributed_type():
    with pytest.raises(ValueError, match="A `distributed_type` must be specified in the config file."):
        BaseConfig.process_config({})
    with pytest.raises(ValueError, match="A `distributed_type` must be specified in the config file."):
        BaseConfig.process_config({"compute_environment": "LOCAL_MACHINE", "mixed_precision": "no"})


# --- ClusterConfig ----------------------------------------------------------------------------------------------


def test_cluster_config_defaults():
    config = make_cluster()
    assert isinstance(config, BaseConfig)
    assert config.compute_environment == ComputeEnvironment.LOCAL_MACHINE
    assert config.distributed_type == DistributedType.NO
    assert config.num_processes == -1
    assert config.machine_rank == 0
    assert config.num_machines == 1
    assert config.gpu_ids is None
    assert config.main_process_ip is None
    assert config.main_process_port is None
    assert config.rdzv_backend == "static"
    assert config.same_network is False
    assert config.main_training_function == "main"
    assert config.enable_cpu_affinity is False
    assert config.downcast_bf16 is False
    assert config.tpu_name is None
    assert config.tpu_zone is None
    assert config.tpu_use_cluster is False
    assert config.tpu_use_sudo is False
    assert config.command_file is None
    assert config.commands is None
    assert config.tpu_vm is None
    assert config.tpu_env is None


def test_cluster_config_plugin_configs_default_to_empty_dicts():
    config = make_cluster()
    assert config.fp8_config == {}
    assert config.deepspeed_config == {}
    assert config.fsdp_config == {}
    assert config.parallelism_config == {}
    assert config.megatron_lm_config == {}
    assert config.mpirun_config == {}
    assert config.dynamo_config == {}

    explicit_none = make_cluster(
        fp8_config=None,
        deepspeed_config=None,
        fsdp_config=None,
        parallelism_config=None,
        megatron_lm_config=None,
        mpirun_config=None,
        dynamo_config=None,
    )
    assert explicit_none == config
    assert explicit_none.fsdp_config == {}


def test_cluster_config_keeps_given_values():
    config = make_cluster(
        distributed_type="MULTI_GPU",
        mixed_precision="bf16",
        debug=True,
        num_processes=2,
        enable_cpu_affinity=True,
        gpu_ids="0,1",
        main_process_port=29500,
        fsdp_config={"fsdp_sharding_strategy": "FULL_SHARD"},
        dynamo_config={"dynamo_backend": "INDUCTOR"},
        mpirun_config={"mpirun_hostfile": "hosts.txt"},
    )
    assert config.distributed_type == DistributedType.MULTI_GPU
    assert config.mixed_precision == "bf16"
    assert config.debug is True
    assert config.num_processes == 2
    assert config.enable_cpu_affinity is True
    assert config.gpu_ids == "0,1"
    assert config.main_process_port == 29500
    assert config.fsdp_config == {"fsdp_sharding_strategy": "FULL_SHARD"}
    assert config.dynamo_config == {"dynamo_backend": "INDUCTOR"}
    assert config.mpirun_config == {"mpirun_hostfile": "hosts.txt"}
    assert config.deepspeed_config == {}


def test_cluster_config_post_init_called_again_changes_nothing():
    config = make_cluster(fsdp_config={"fsdp_sharding_strategy": "FULL_SHARD"})
    assert config.__post_init__() is None
    assert config == make_cluster(fsdp_config={"fsdp_sharding_strategy": "FULL_SHARD"})
    assert config.deepspeed_config == {}
    assert config.dynamo_config == {}


def test_cluster_config_rejects_unknown_distributed_type():
    with pytest.raises(ValueError):
        make_cluster(distributed_type="DATA_PARALLEL")


def test_cluster_config_to_dict_drops_none_and_empty_dicts():
    result = make_cluster().to_dict()
    assert result == CLUSTER_DEFAULT_DICT
    assert not any(isinstance(value, enum.Enum) for value in result.values())


def test_cluster_config_to_dict_keeps_filled_dicts_and_repeats():
    config = make_cluster(
        distributed_type="MULTI_GPU",
        num_processes=2,
        gpu_ids="all",
        fsdp_config={"fsdp_sharding_strategy": "FULL_SHARD"},
        dynamo_config={"dynamo_backend": "INDUCTOR"},
    )
    expected = dict(CLUSTER_DEFAULT_DICT)
    expected.update(
        distributed_type="MULTI_GPU",
        num_processes=2,
        gpu_ids="all",
        fsdp_config={"fsdp_sharding_strategy": "FULL_SHARD"},
        dynamo_config={"dynamo_backend": "INDUCTOR"},
    )
    first = dict(config.to_dict())
    assert first == expected
    # A second call gives the same content.
    assert dict(config.to_dict()) == expected


# --- SageMakerConfig --------------------------------------------------------------------------------------------


def test_sagemaker_config_defaults():
    config = make_sagemaker()
    assert isinstance(config, BaseConfig)
    assert config.compute_environment == ComputeEnvironment.AMAZON_SAGEMAKER
    assert config.distributed_type == "DATA_PARALLEL"
    assert isinstance(config.distributed_type, enum.Enum)
    assert not isinstance(config.distributed_type, DistributedType)
    assert config.ec2_instance_type == "ml.p3.2xlarge"
    assert config.iam_role_name == "my_role"
    assert config.image_uri is None
    assert config.profile is None
    assert config.region == "us-east-1"
    assert config.num_machines == 1
    assert config.gpu_ids == "all"
    assert config.base_job_name == "accelerate-sagemaker-1"
    assert config.pytorch_version == "1.10.2"
    assert config.transformers_version == "4.17.0"
    assert config.py_version == "py38"
    assert config.sagemaker_inputs_file is None
    assert config.sagemaker_metrics_file is None
    assert config.additional_args is None
    assert config.dynamo_config == {}
    assert config.enable_cpu_affinity is False


def test_sagemaker_config_requires_instance_type_and_role():
    with pytest.raises(TypeError):
        SageMakerConfig(
            compute_environment="AMAZON_SAGEMAKER",
            distributed_type="NO",
            mixed_precision="no",
            use_cpu=False,
            debug=False,
        )


def test_sagemaker_config_to_dict():
    assert make_sagemaker().to_dict() == SAGEMAKER_DEFAULT_DICT
    with_extras = make_sagemaker(profile="hf-sm", additional_args={"max_run": 3600}, num_machines=2).to_dict()
    expected = dict(SAGEMAKER_DEFAULT_DICT)
    expected.update(profile="hf-sm", additional_args={"max_run": 3600}, num_machines=2)
    assert with_extras == expected


# --- JSON and YAML files ----------------------------------------------------------------------------------------


def test_to_json_file_writes_sorted_indented_json(tmp_path):
    path = tmp_path / "config.json"
    make_base().to_json_file(str(path))
    assert read_lines(path) == [
        "{",
        '  "compute_environment": "LOCAL_MACHINE",',
        '  "debug": false,',
        '  "distributed_type": "NO",',
        '  "mixed_precision": "fp16",',
        '  "use_cpu": false',
        "}",
    ]


def test_cluster_config_json_round_trip(tmp_path):
    path = tmp_path / "cluster.json"
    fsdp_config = {"fsdp_sharding_strategy": "FULL_SHARD"}
    make_cluster(distributed_type="MULTI_GPU", num_processes=2, fsdp_config=dict(fsdp_config)).to_json_file(str(path))
    expected = dict(CLUSTER_DEFAULT_DICT)
    expected.update(distributed_type="MULTI_GPU", num_processes=2, fsdp_config=dict(fsdp_config))
    with open(path, encoding="utf-8") as f:
        assert json.load(f) == expected

    loaded = ClusterConfig.from_json_file(str(path))
    assert isinstance(loaded, ClusterConfig)
    assert loaded == make_cluster(
        distributed_type="MULTI_GPU", num_processes=2, fsdp_config={"fsdp_sharding_strategy": "FULL_SHARD"}
    )
    assert loaded.distributed_type == DistributedType.MULTI_GPU
    assert loaded.deepspeed_config == {}


def test_cluster_config_yaml_round_trip(tmp_path):
    path = tmp_path / "cluster.yaml"
    make_cluster(mixed_precision="no", gpu_ids="all", dynamo_config={"dynamo_backend": "INDUCTOR"}).to_yaml_file(
        str(path)
    )
    expected = dict(CLUSTER_DEFAULT_DICT)
    expected.update(mixed_precision="no", gpu_ids="all", dynamo_config={"dynamo_backend": "INDUCTOR"})
    with open(path, encoding="utf-8") as f:
        assert yaml.safe_load(f) == expected

    loaded = ClusterConfig.from_yaml_file(str(path))
    assert isinstance(loaded, ClusterConfig)
    assert loaded == make_cluster(mixed_precision="no", gpu_ids="all", dynamo_config={"dynamo_backend": "INDUCTOR"})
    # The string `no` stays a string and does not become a YAML boolean.
    assert loaded.mixed_precision == "no"


def test_sagemaker_config_round_trips(tmp_path):
    json_path = tmp_path / "sagemaker.json"
    yaml_path = tmp_path / "sagemaker.yaml"
    make_sagemaker(profile="hf-sm").to_json_file(str(json_path))
    make_sagemaker(profile="hf-sm").to_yaml_file(str(yaml_path))
    expected = dict(SAGEMAKER_DEFAULT_DICT)
    expected.update(profile="hf-sm")
    with open(json_path, encoding="utf-8") as f:
        assert json.load(f) == expected
    with open(yaml_path, encoding="utf-8") as f:
        assert yaml.safe_load(f) == expected

    assert SageMakerConfig.from_json_file(str(json_path)) == make_sagemaker(profile="hf-sm")
    assert SageMakerConfig.from_yaml_file(str(yaml_path)) == make_sagemaker(profile="hf-sm")


def test_from_json_file_upgrades_old_format(tmp_path):
    path = write_text(tmp_path / "old.json", json.dumps({"distributed_type": "NO", "fp16": True}))
    loaded = ClusterConfig.from_json_file(path)
    assert loaded == make_cluster(mixed_precision="fp16", num_processes=1)
    assert loaded.compute_environment == ComputeEnvironment.LOCAL_MACHINE


def test_from_yaml_file_upgrades_old_format(tmp_path):
    path = write_text(
        tmp_path / "old.yaml",
        "compute_environment: LOCAL_MACHINE\ndistributed_type: MULTI_GPU\nfp16: false\n"
        "dynamo_backend: INDUCTOR\nnum_processes: 2\n",
    )
    loaded = ClusterConfig.from_yaml_file(path)
    assert loaded == make_cluster(
        distributed_type="MULTI_GPU",
        mixed_precision=None,
        num_processes=2,
        dynamo_config={"dynamo_backend": "INDUCTOR"},
    )


def test_from_json_file_reports_unknown_keys_sorted(tmp_path):
    path = write_text(tmp_path / "bad.json", json.dumps({"distributed_type": "NO", "zzz": 1, "aaa": 2}))
    with pytest.raises(ValueError) as error:
        ClusterConfig.from_json_file(path)
    assert str(error.value) == (
        f"The config file at {path} had unknown keys (['aaa', 'zzz']), please try upgrading your `accelerate`"
        " version or fix (and potentially remove) these keys from your config file."
    )


def test_from_yaml_file_reports_unknown_keys_sorted(tmp_path):
    path = write_text(tmp_path / "bad.yaml", "distributed_type: MULTI_GPU\ninvalid_key: 1\nanother_invalid_key: 2\n")
    with pytest.raises(ValueError) as error:
        ClusterConfig.from_yaml_file(path)
    assert str(error.value) == (
        f"The config file at {path} had unknown keys (['another_invalid_key', 'invalid_key']), please try upgrading"
        " your `accelerate` version or fix (and potentially remove) these keys from your config file."
    )


def test_cluster_keys_are_unknown_to_sagemaker_config(tmp_path):
    path = tmp_path / "cluster.yaml"
    make_cluster().to_yaml_file(str(path))
    with pytest.raises(ValueError, match="had unknown keys"):
        SageMakerConfig.from_yaml_file(str(path))
    assert ClusterConfig.from_yaml_file(str(path)) == make_cluster()


def test_files_without_distributed_type_are_refused(tmp_path):
    json_path = write_text(tmp_path / "nothing.json", json.dumps({"mixed_precision": "no"}))
    yaml_path = write_text(tmp_path / "nothing.yaml", "mixed_precision: 'no'\n")
    with pytest.raises(ValueError, match="A `distributed_type` must be specified in the config file."):
        ClusterConfig.from_json_file(json_path)
    with pytest.raises(ValueError, match="A `distributed_type` must be specified in the config file."):
        ClusterConfig.from_yaml_file(yaml_path)


# --- load_config_from_file --------------------------------------------------------------------------------------


def test_load_config_from_file_missing_file(tmp_path):
    path = str(tmp_path / "missing.yaml")
    with pytest.raises(FileNotFoundError) as error:
        load_config_from_file(path)
    assert str(error.value) == (
        f"The passed configuration file `{path}` does not exist. "
        "Please pass an existing file to `accelerate launch`, or use the default one "
        "created through `accelerate config` and run `accelerate launch` "
        "without the `--config_file` argument."
    )


@pytest.mark.parametrize("name", ["config.json", "config.yaml"])
def test_load_config_from_file_picks_cluster_config(tmp_path, name):
    path = tmp_path / name
    config = make_cluster(distributed_type="MULTI_CPU", use_cpu=True, num_processes=4)
    if name.endswith(".json"):
        config.to_json_file(str(path))
    else:
        config.to_yaml_file(str(path))
    loaded = load_config_from_file(str(path))
    assert isinstance(loaded, ClusterConfig)
    assert loaded == make_cluster(distributed_type="MULTI_CPU", use_cpu=True, num_processes=4)


@pytest.mark.parametrize("name", ["config.json", "config.yaml"])
def test_load_config_from_file_picks_sagemaker_config(tmp_path, name):
    path = tmp_path / name
    config = make_sagemaker(region="eu-west-1")
    if name.endswith(".json"):
        config.to_json_file(str(path))
    else:
        config.to_yaml_file(str(path))
    loaded = load_config_from_file(str(path))
    assert isinstance(loaded, SageMakerConfig)
    assert not isinstance(loaded, ClusterConfig)
    assert loaded == make_sagemaker(region="eu-west-1")
    assert loaded.region == "eu-west-1"


def test_load_config_from_file_without_compute_environment_is_a_cluster_config(tmp_path):
    json_path = write_text(tmp_path / "plain.json", json.dumps({"distributed_type": "NO", "mixed_precision": "no"}))
    yaml_path = write_text(tmp_path / "plain.yaml", "distributed_type: 'NO'\nmixed_precision: 'no'\n")
    expected = make_cluster(mixed_precision="no", num_processes=1)
    from_json = load_config_from_file(json_path)
    from_yaml = load_config_from_file(yaml_path)
    assert isinstance(from_json, ClusterConfig)
    assert isinstance(from_yaml, ClusterConfig)
    assert from_json == expected
    assert from_yaml == expected


def test_load_config_from_file_format_follows_the_file_name(tmp_path):
    yaml_text = "compute_environment: LOCAL_MACHINE\ndistributed_type: MULTI_GPU\nmixed_precision: bf16\n"
    # Any name that does not end in `.json` is read as YAML.
    other = write_text(tmp_path / "config.cfg", yaml_text)
    loaded = load_config_from_file(other)
    assert isinstance(loaded, ClusterConfig)
    assert loaded == make_cluster(distributed_type="MULTI_GPU", mixed_precision="bf16")
    # The same text in a file named `.json` is read as JSON, which it is not.
    as_json = write_text(tmp_path / "config.json", yaml_text)
    with pytest.raises(json.JSONDecodeError):
        load_config_from_file(as_json)


def test_load_config_from_file_reports_unknown_keys(tmp_path):
    path = write_text(
        tmp_path / "invalid_keys.yaml",
        "compute_environment: LOCAL_MACHINE\ndistributed_type: 'NO'\ninvalid_key: a\nanother_invalid_key: b\n",
    )
    with pytest.raises(ValueError) as error:
        load_config_from_file(path)
    assert str(error.value) == (
        f"The config file at {path} had unknown keys (['another_invalid_key', 'invalid_key']), please try upgrading"
        " your `accelerate` version or fix (and potentially remove) these keys from your config file."
    )
