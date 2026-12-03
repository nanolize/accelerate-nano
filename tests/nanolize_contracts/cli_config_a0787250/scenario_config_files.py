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
import json

from accelerate.commands.config.config_args import BaseConfig, ClusterConfig, SageMakerConfig, load_config_from_file


def cluster(**overrides):
    kwargs = {
        "compute_environment": "LOCAL_MACHINE",
        "distributed_type": "NO",
        "mixed_precision": "no",
        "use_cpu": False,
        "debug": False,
    }
    kwargs.update(overrides)
    return ClusterConfig(**kwargs)


def sagemaker(**overrides):
    kwargs = {
        "compute_environment": "AMAZON_SAGEMAKER",
        "distributed_type": "NO",
        "mixed_precision": "fp16",
        "use_cpu": False,
        "debug": False,
        "ec2_instance_type": "ml.g4dn.xlarge",
        "iam_role_name": "my_role",
    }
    kwargs.update(overrides)
    return SageMakerConfig(**kwargs)


def lines(path):
    with open(path, encoding="utf-8", newline="") as f:
        return f.read().splitlines()


def scenario_cluster_config_default_yaml_lines(tmp_path):
    path = tmp_path / "config.yaml"
    cluster().to_yaml_file(str(path))
    return lines(path)


def scenario_cluster_config_default_json_lines(tmp_path):
    path = tmp_path / "config.json"
    cluster().to_json_file(str(path))
    return lines(path)


def scenario_cluster_config_multi_gpu_with_plugin_dicts_yaml_lines(tmp_path):
    path = tmp_path / "config.yaml"
    cluster(
        distributed_type="MULTI_GPU",
        mixed_precision="bf16",
        num_processes=4,
        gpu_ids="0,1,2,3",
        fsdp_config={"fsdp_sharding_strategy": "FULL_SHARD", "fsdp_offload_params": False},
        dynamo_config={"dynamo_backend": "INDUCTOR"},
        tpu_env=["A=1"],
    ).to_yaml_file(str(path))
    return lines(path)


def scenario_sagemaker_config_default_yaml_lines(tmp_path):
    path = tmp_path / "config.yaml"
    sagemaker().to_yaml_file(str(path))
    return lines(path)


def scenario_sagemaker_config_with_profile_json_lines(tmp_path):
    path = tmp_path / "config.json"
    sagemaker(profile="hf-sm", additional_args={"max_run": 60}, distributed_type="MODEL_PARALLEL").to_json_file(
        str(path)
    )
    return lines(path)


def scenario_base_config_to_dict_called_twice():
    config = BaseConfig(
        compute_environment="LOCAL_MACHINE",
        distributed_type="MULTI_CPU",
        mixed_precision="no",
        use_cpu=True,
        debug=True,
    )
    return [sorted(config.to_dict().items()), sorted(config.to_dict().items())]


def scenario_process_config_empty_dict():
    return BaseConfig.process_config({})


def scenario_process_config_old_keys_fp16_and_dynamo_backend():
    result = BaseConfig.process_config({"distributed_type": "MULTI_GPU", "fp16": True, "dynamo_backend": "NO"})
    return sorted((key, str(value)) for key, value in result.items())


def scenario_process_config_distributed_type_no_as_enum_string():
    result = BaseConfig.process_config({"distributed_type": "NO", "compute_environment": "LOCAL_MACHINE"})
    return sorted((key, str(value)) for key, value in result.items())


def scenario_cluster_config_unknown_compute_environment():
    return cluster(compute_environment="THE_MOON")


def scenario_cluster_config_sagemaker_distributed_type_on_local_machine():
    return cluster(distributed_type="MODEL_PARALLEL")


def scenario_sagemaker_config_local_distributed_type():
    return sagemaker(distributed_type="MULTI_GPU")


def scenario_load_missing_relative_file():
    return load_config_from_file("no_such_folder/no_such_config.yaml")


def scenario_load_json_with_old_keys_gives_cluster_dict(tmp_path):
    path = tmp_path / "old.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"distributed_type": "MULTI_GPU", "fp16": True, "dynamo_backend": "NO", "num_processes": 2}, f)
    config = load_config_from_file(str(path))
    return [config.__class__.__name__, sorted(config.to_dict().items())]


def scenario_load_yaml_sagemaker_gives_sagemaker_dict(tmp_path):
    path = tmp_path / "sagemaker.yaml"
    with open(path, "w", encoding="utf-8") as f:
        f.write(
            "compute_environment: AMAZON_SAGEMAKER\ndistributed_type: DATA_PARALLEL\nmixed_precision: fp16\n"
            "ec2_instance_type: ml.p3.16xlarge\niam_role_name: my_role\nnum_machines: 2\n"
        )
    config = load_config_from_file(str(path))
    return [config.__class__.__name__, sorted(config.to_dict().items())]


def scenario_load_yaml_sagemaker_without_role(tmp_path):
    path = tmp_path / "sagemaker.yaml"
    with open(path, "w", encoding="utf-8") as f:
        f.write("compute_environment: AMAZON_SAGEMAKER\ndistributed_type: DATA_PARALLEL\nmixed_precision: fp16\n")
    try:
        load_config_from_file(str(path))
    except TypeError as error:
        return "TypeError" if "iam_role_name" in str(error) else "TypeError without the field name"
    return "loaded"


def scenario_base_config_from_json_file_of_smallest_config(tmp_path):
    path = tmp_path / "smallest.json"
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"distributed_type": "NO"}))
    try:
        BaseConfig.from_json_file(str(path))
    except ValueError as error:
        return str(error).replace(str(path), "<file>")
    return "loaded"
