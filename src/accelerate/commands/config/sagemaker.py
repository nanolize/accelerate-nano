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

import json
import os

from ...utils.constants import SAGEMAKER_PARALLEL_EC2_INSTANCES
from ...utils.dataclasses import ComputeEnvironment, SageMakerDistributedType
from ...utils.imports import is_boto3_available
from .config_args import SageMakerConfig
from .config_utils import (
    _ask_choice,
    _ask_dynamo_config,
    _ask_field,
    _ask_options,
    _ask_yes_no,
    _convert_mixed_precision,
    _convert_sagemaker_distributed_mode,
)


if is_boto3_available():
    import boto3  # noqa: F401

_SAGEMAKER_PERMISSIONS = [
    "sagemaker:*",
    "ecr:GetDownloadUrlForLayer",
    "ecr:BatchGetImage",
    "ecr:BatchCheckLayerAvailability",
    "ecr:GetAuthorizationToken",
    "cloudwatch:PutMetricData",
    "cloudwatch:GetMetricData",
    "cloudwatch:GetMetricStatistics",
    "cloudwatch:ListMetrics",
    "logs:CreateLogGroup",
    "logs:CreateLogStream",
    "logs:DescribeLogStreams",
    "logs:PutLogEvents",
    "logs:GetLogEvents",
    "s3:CreateBucket",
    "s3:ListBucket",
    "s3:GetBucketLocation",
    "s3:GetObject",
    "s3:PutObject",
]


def _policy(**statement):
    return json.dumps({"Version": "2012-10-17", "Statement": [{"Effect": "Allow", **statement}]}, indent=2)


def _create_iam_role_for_sagemaker(role_name):
    iam_client = boto3.client("iam")
    try:
        # a role that SageMaker may assume, with the permissions a training job needs
        iam_client.create_role(
            RoleName=role_name,
            AssumeRolePolicyDocument=_policy(Principal={"Service": "sagemaker.amazonaws.com"}, Action="sts:AssumeRole"),
        )
        iam_client.put_role_policy(
            RoleName=role_name,
            PolicyName=f"{role_name}_policy_permission",
            PolicyDocument=_policy(Action=_SAGEMAKER_PERMISSIONS, Resource="*"),
        )
    except iam_client.exceptions.EntityAlreadyExistsException:
        print(f"role {role_name} already exists. Using existing one")


def _get_iam_role_arn(role_name):
    iam_client = boto3.client("iam")
    return iam_client.get_role(RoleName=role_name)["Role"]["Arn"]


def _ask_lowercase_if(question, input_text):
    """Asks the yes/no `question` and, when the answer is yes, for the lowercased value of `input_text`."""
    if _ask_yes_no(question):
        return _ask_field(input_text, lambda x: str(x).lower())
    return None


def get_sagemaker_input():
    """Asks about the SageMaker setup; the credentials go into the AWS environment variables of this process."""
    credentials_configuration = _ask_options(
        "How do you want to authorize?",
        ["AWS Profile", "Credentials (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY) "],
        int,
    )
    aws_profile = None
    if credentials_configuration == 0:
        aws_profile = _ask_field("Enter your AWS Profile name: [default] ", default="default")
        os.environ["AWS_PROFILE"] = aws_profile
    else:
        print(
            "Note you will need to provide AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY when you launch you training script with,"
            "`accelerate launch --aws_access_key_id XXX --aws_secret_access_key YYY`"
        )
        os.environ["AWS_ACCESS_KEY_ID"] = _ask_field("AWS Access Key ID: ")
        os.environ["AWS_SECRET_ACCESS_KEY"] = _ask_field("AWS Secret Access Key: ")

    aws_region = _ask_field("Enter your AWS Region: [us-east-1]", default="us-east-1")
    os.environ["AWS_DEFAULT_REGION"] = aws_region

    role_management = _ask_options(
        "Do you already have an IAM Role for executing Amazon SageMaker Training Jobs?",
        ["Provide IAM Role name", "Create new IAM role using credentials"],
        int,
    )
    if role_management == 0:
        iam_role_name = _ask_field("Enter your IAM role name: ")
    else:
        iam_role_name = "accelerate_sagemaker_execution_role"
        print(f'Accelerate will create an iam role "{iam_role_name}" using the provided credentials')
        _create_iam_role_for_sagemaker(iam_role_name)

    docker_image = _ask_lowercase_if(
        "Do you want to use custom Docker image? [yes/NO]: ", "Enter your Docker image: "
    )
    sagemaker_inputs_file = _ask_lowercase_if(
        "Do you want to provide SageMaker input channels with data locations? [yes/NO]: ",
        "Enter the path to the SageMaker inputs TSV file with columns (channel_name, data_location): ",
    )
    sagemaker_metrics_file = _ask_lowercase_if(
        "Do you want to enable SageMaker metrics? [yes/NO]: ",
        "Enter the path to the SageMaker metrics TSV file with columns (metric_name, metric_regex): ",
    )

    distributed_type = _ask_options(
        "What is the distributed mode?",
        ["No distributed training", "Data parallelism"],
        _convert_sagemaker_distributed_mode,
    )
    dynamo_config, use_dynamo = _ask_dynamo_config(mode_default="default")

    ec2_instance_query = "Which EC2 instance type you want to use for your training?"
    debug = False
    num_machines = 1
    if distributed_type != SageMakerDistributedType.NO:
        ec2_instance_type = _ask_choice(ec2_instance_query, SAGEMAKER_PARALLEL_EC2_INSTANCES)
        debug = _ask_yes_no(
            "Should distributed operations be checked while running for errors? This can avoid timeout issues but will be slower. [yes/NO]: "
        )
        num_machines = _ask_field("How many machines do you want use? [1]: ", int, default=1)
    else:
        ec2_instance_type = _ask_field(
            ec2_instance_query + "? [ml.p3.2xlarge]:", lambda x: str(x).lower(), default="ml.p3.2xlarge"
        )

    mixed_precision = _ask_options(
        "Do you wish to use FP16 or BF16 (mixed precision)?",
        ["no", "fp16", "bf16", "fp8"],
        _convert_mixed_precision,
    )

    if use_dynamo and mixed_precision == "no":
        print(
            "Torch dynamo used without mixed precision requires TF32 to be efficient. Accelerate will enable it by default when launching your scripts."
        )

    return SageMakerConfig(
        image_uri=docker_image,
        compute_environment=ComputeEnvironment.AMAZON_SAGEMAKER,
        distributed_type=distributed_type,
        use_cpu=False,
        dynamo_config=dynamo_config,
        ec2_instance_type=ec2_instance_type,
        profile=aws_profile,
        region=aws_region,
        iam_role_name=iam_role_name,
        mixed_precision=mixed_precision,
        num_machines=num_machines,
        sagemaker_inputs_file=sagemaker_inputs_file,
        sagemaker_metrics_file=sagemaker_metrics_file,
        debug=debug,
    )
