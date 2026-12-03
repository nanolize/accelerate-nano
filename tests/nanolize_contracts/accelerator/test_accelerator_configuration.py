"""The Accelerator's constructor, its read-only configuration and its process helpers, on the CPU."""
import os
import warnings

import pytest
import torch

import accelerate
from accelerate import Accelerator, DistributedType
from accelerate.test_utils.testing import AccelerateTestCase
from accelerate.utils import DataLoaderConfiguration, GradientAccumulationPlugin, ProjectConfiguration


ENVIRONMENT = (
    "ACCELERATE_MIXED_PRECISION",
    "ACCELERATE_GRADIENT_ACCUMULATION_STEPS",
    "ACCELERATE_USE_PARALLELISM_CONFIG",
    "ACCELERATE_USE_FSDP",
    "ACCELERATE_USE_DEEPSPEED",
    "ACCELERATE_DYNAMO_BACKEND",
)


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    for name in ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)
    yield
    # The public test case resets the shared accelerator state when it is torn down.
    AccelerateTestCase().tearDown()


def test_version_is_exported():
    accelerator = Accelerator(cpu=True)
    assert accelerator.device.type == "cpu"
    assert accelerate.__version__ == "1.17.0.dev0"


def test_defaults_of_a_single_cpu_process():
    accelerator = Accelerator(cpu=True)
    assert accelerator.device == torch.device("cpu")
    assert accelerator.num_processes == 1
    assert accelerator.process_index == 0
    assert accelerator.local_process_index == 0
    assert accelerator.is_main_process is True
    assert accelerator.is_local_main_process is True
    assert accelerator.is_last_process is True
    assert accelerator.use_distributed is False
    assert accelerator.multi_device is False
    assert accelerator.distributed_type == DistributedType.NO
    assert accelerator.mixed_precision == "no"
    assert accelerator.gradient_accumulation_steps == 1
    assert accelerator.sync_gradients is True
    assert accelerator.is_fsdp2 is False
    assert accelerator.is_composable_parallelism_enabled is False
    assert accelerator.parallelism_config is None
    assert accelerator.torch_device_mesh is None
    assert accelerator.deepspeed_plugin is None
    assert accelerator.should_save_model is True


def test_default_dataloader_and_project_settings():
    accelerator = Accelerator(cpu=True)
    assert accelerator.split_batches is False
    assert accelerator.dispatch_batches is None
    assert accelerator.even_batches is True
    assert accelerator.use_seedable_sampler is False
    assert accelerator.non_blocking is False
    assert accelerator.use_stateful_dataloader is False
    assert accelerator.project_dir is None
    assert accelerator.logging_dir is None
    assert accelerator.save_iteration == 0


def test_dataloader_configuration_is_reflected(tmp_path):
    config = DataLoaderConfiguration(
        split_batches=True, dispatch_batches=True, even_batches=False, use_seedable_sampler=True, non_blocking=True
    )
    accelerator = Accelerator(cpu=True, dataloader_config=config)
    assert accelerator.split_batches is True
    assert accelerator.dispatch_batches is True
    assert accelerator.even_batches is False
    assert accelerator.use_seedable_sampler is True
    assert accelerator.non_blocking is True
    accelerator.even_batches = True
    assert accelerator.even_batches is True


def test_project_dir_is_also_the_logging_dir(tmp_path):
    directory = str(tmp_path)
    accelerator = Accelerator(cpu=True, project_dir=directory)
    assert accelerator.project_dir == directory
    assert accelerator.logging_dir == directory
    assert accelerator.save_iteration == 0


def test_project_configuration_is_reflected(tmp_path):
    directory = str(tmp_path)
    logs = os.path.join(directory, "logs")
    config = ProjectConfiguration(project_dir=directory, logging_dir=logs, iteration=5)
    accelerator = Accelerator(cpu=True, project_config=config)
    assert accelerator.project_dir == directory
    assert accelerator.logging_dir == logs
    assert accelerator.save_iteration == 5


def test_project_dir_fills_a_configuration_without_one(tmp_path):
    directory = str(tmp_path)
    accelerator = Accelerator(cpu=True, project_dir=directory, project_config=ProjectConfiguration())
    assert accelerator.project_dir == directory
    assert accelerator.logging_dir == directory


@pytest.mark.parametrize("precision", ["no", "bf16"])
def test_mixed_precision_is_kept(precision):
    accelerator = Accelerator(cpu=True, mixed_precision=precision)
    assert accelerator.mixed_precision == precision


def test_unknown_mixed_precision_is_refused():
    with pytest.raises(ValueError) as error:
        Accelerator(cpu=True, mixed_precision="fp32")
    assert str(error.value) == "Unknown mixed_precision mode: fp32. Choose between ['no', 'fp8', 'fp16', 'bf16']"


def test_dynamo_plugin_and_backend_together_are_refused():
    with pytest.raises(ValueError) as error:
        Accelerator(cpu=True, dynamo_backend="no", dynamo_plugin=object())
    assert str(error.value) == (
        "You cannot pass in both `dynamo_plugin` and `dynamo_backend`, please only pass in one."
    )


def test_both_deepspeed_arguments_are_refused():
    with pytest.raises(ValueError) as error:
        Accelerator(cpu=True, deepspeed_plugin=object(), deepspeed_plugins=object())
    assert str(error.value) == "You cannot pass in both `deepspeed_plugins` and `deepspeed_plugin`."


def test_accumulation_steps_and_plugin_together_are_refused():
    plugin = GradientAccumulationPlugin(num_steps=2)
    with pytest.raises(ValueError) as error:
        Accelerator(cpu=True, gradient_accumulation_steps=2, gradient_accumulation_plugin=plugin)
    assert str(error.value) == (
        "You can only pass one of `gradient_accumulation_steps` and `gradient_accumulation_plugin`. "
        "Please only pass in the created `GradientAccumulationPlugin` object."
    )


def test_accumulation_plugin_alone_sets_the_steps():
    accelerator = Accelerator(cpu=True, gradient_accumulation_plugin=GradientAccumulationPlugin(num_steps=4))
    assert accelerator.gradient_accumulation_steps == 4


def test_accumulation_steps_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("ACCELERATE_GRADIENT_ACCUMULATION_STEPS", "7")
    accelerator = Accelerator(cpu=True)
    assert accelerator.gradient_accumulation_steps == 7


def test_unknown_tracker_name_is_refused():
    with pytest.raises(ValueError) as error:
        Accelerator(cpu=True, log_with="nonexistent")
    assert str(error.value).startswith("Unsupported logging capability: nonexistent. Choose between ")


def test_parallel_ranks_without_a_parallelism_config():
    accelerator = Accelerator(cpu=True)
    with pytest.raises(RuntimeError) as error:
        accelerator.tensor_parallel_rank
    assert str(error.value) == "Tensor parallelism is not configured. Set `parallelism_config` first."
    with pytest.raises(RuntimeError) as error:
        accelerator.data_parallel_rank
    assert str(error.value) == "Data parallelism is not configured. Set `parallelism_config` first."
    with pytest.raises(RuntimeError) as error:
        accelerator.data_parallel_shard_rank
    assert str(error.value) == "Shard-based data parallelism is not configured. Set `parallelism_config` first."


def test_pipeline_and_context_parallel_ranks_are_not_supported():
    accelerator = Accelerator(cpu=True)
    with pytest.raises(NotImplementedError) as error:
        accelerator.pipeline_parallel_rank
    assert str(error.value) == "Pipeline parallelism is currently not supported in Accelerate."
    with pytest.raises(NotImplementedError) as error:
        accelerator.context_parallel_rank
    assert str(error.value) == "Context parallelism is currently not supported in Accelerate."


def test_process_decorators_run_the_function_in_a_single_process():
    accelerator = Accelerator(cpu=True)
    calls = []

    def record(value, scale=1):
        calls.append(value)
        return value * scale

    assert accelerator.on_main_process(record)(2, scale=3) == 6
    assert accelerator.on_local_main_process(record)(3) == 3
    assert accelerator.on_last_process(record)(4, scale=2) == 8
    assert accelerator.on_process(record, process_index=0)(5) == 5
    assert accelerator.on_local_process(record, local_process_index=0)(6, scale=2) == 12
    assert calls == [2, 3, 4, 5, 6]


def test_process_decorators_take_the_index_before_the_function():
    accelerator = Accelerator(cpu=True)

    @accelerator.on_process(process_index=0)
    def on_first(value):
        return value + 1

    @accelerator.on_local_process(local_process_index=0)
    def on_local_first(value):
        return value + 2

    assert on_first(1) == 2
    assert on_local_first(1) == 3


def test_print_writes_like_print(capsys):
    accelerator = Accelerator(cpu=True)
    accelerator.print("a", "b", sep="-")
    accelerator.print()
    accelerator.print(1, end="!")
    assert capsys.readouterr().out == "a-b\n\n1!"


def test_split_between_processes_gives_a_single_process_everything():
    accelerator = Accelerator(cpu=True)
    with accelerator.split_between_processes(["a", "b", "c"]) as items:
        assert items == ["a", "b", "c"]
    with accelerator.split_between_processes([]) as items:
        assert items == []
    with accelerator.split_between_processes({"x": [1, 2], "y": [3, 4]}, apply_padding=True) as items:
        assert items == {"x": [1, 2], "y": [3, 4]}
    with accelerator.split_between_processes(torch.tensor([1, 2, 3])) as items:
        assert items.tolist() == [1, 2, 3]


def test_gather_returns_the_values_of_a_single_process():
    accelerator = Accelerator(cpu=True)
    assert accelerator.gather(torch.tensor([1, 2])).tolist() == [1, 2]
    gathered = accelerator.gather({"a": torch.tensor([1.0, 2.0]), "b": [torch.tensor([3])]})
    assert sorted(gathered) == ["a", "b"]
    assert gathered["a"].tolist() == [1.0, 2.0]
    assert len(gathered["b"]) == 1
    assert gathered["b"][0].tolist() == [3]


def test_join_uneven_inputs_is_silent_without_distribution():
    accelerator = Accelerator(cpu=True)
    model = torch.nn.Linear(1, 1)
    ran = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with accelerator.join_uneven_inputs([model], even_batches=False):
            ran.append(accelerator.even_batches)
    assert ran == [True]
    assert [str(warning.message) for warning in caught] == []
    assert accelerator.even_batches is True
