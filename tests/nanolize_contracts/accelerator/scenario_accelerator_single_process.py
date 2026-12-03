import torch

from accelerate import Accelerator
from accelerate.test_utils.testing import AccelerateTestCase
from accelerate.utils import DataLoaderConfiguration


def fresh(**kwargs):
    # The public test case resets the shared accelerator state when it is torn down.
    AccelerateTestCase().tearDown()
    return Accelerator(cpu=True, **kwargs)


def scenario_print_with_separator_and_end():
    accelerator = fresh()
    accelerator.print("loss", 0.5, sep="=", end=";\n")
    accelerator.print()


def scenario_mixed_precision_given_as_unknown_word():
    return fresh(mixed_precision="half")


def scenario_mixed_precision_given_as_empty_string():
    return fresh(mixed_precision="")


def scenario_gradient_accumulation_steps_of_two_over_five_blocks():
    accelerator = fresh(gradient_accumulation_steps=2)
    seen = []
    for step in range(5):
        with accelerator.accumulate():
            seen.append(accelerator.sync_gradients)
    return seen


def scenario_main_process_first_contexts_nested():
    accelerator = fresh()
    ran = []
    with accelerator.main_process_first():
        ran.append("main")
        with accelerator.local_main_process_first():
            ran.append("local")
    return ran


def scenario_no_sync_and_trigger_sync_on_a_plain_model():
    accelerator = fresh()
    model = torch.nn.Linear(2, 1)
    ran = []
    with accelerator.no_sync(model):
        ran.append("no_sync")
    with Accelerator.trigger_sync_in_backward(model):
        ran.append("trigger")
    return ran


def scenario_split_between_processes_tuple_with_padding():
    accelerator = fresh()
    with accelerator.split_between_processes((1, 2, 3), apply_padding=True) as items:
        return items


def scenario_split_between_processes_dict_of_uneven_lists():
    accelerator = fresh()
    with accelerator.split_between_processes({"a": [1, 2], "b": [3]}) as items:
        return items


def scenario_gather_of_plain_values():
    accelerator = fresh()
    return accelerator.gather([1, "x", None])


def scenario_gather_of_nested_tensors():
    accelerator = fresh()
    gathered = accelerator.gather({"a": torch.tensor([1, 2]), "b": (torch.tensor([3.5]),)})
    return {"a": gathered["a"].tolist(), "b": [item.tolist() for item in gathered["b"]]}


def scenario_check_trigger_before_and_after_set_trigger():
    accelerator = fresh()
    first = accelerator.check_trigger()
    accelerator.set_trigger()
    return [first, accelerator.check_trigger(), accelerator.check_trigger()]


def scenario_clip_grad_norm_of_zero_gradient():
    accelerator = fresh()
    weight = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    accelerator.backward((weight * 0).sum())
    norm = accelerator.clip_grad_norm_([weight], 1.0)
    return [round(float(norm), 6), weight.grad.tolist()]


def scenario_clip_grad_value_of_zero_limit():
    accelerator = fresh()
    weight = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    accelerator.backward((weight * weight).sum())
    accelerator.clip_grad_value_([weight], 0.0)
    return [abs(value) for value in weight.grad.tolist()]


def scenario_backward_with_three_accumulation_steps():
    accelerator = fresh(gradient_accumulation_steps=3)
    weight = torch.nn.Parameter(torch.tensor([3.0]))
    accelerator.backward((weight * 6).sum())
    return [round(value, 6) for value in weight.grad.tolist()]


def scenario_register_for_checkpointing_of_a_number():
    accelerator = fresh()
    accelerator.register_for_checkpointing(5)


def scenario_load_state_without_directory():
    accelerator = fresh()
    accelerator.load_state()


def scenario_dataloader_config_with_split_batches_and_uneven_batches():
    accelerator = fresh(dataloader_config=DataLoaderConfiguration(split_batches=True, even_batches=False))
    return [
        accelerator.split_batches,
        accelerator.even_batches,
        accelerator.dispatch_batches,
        accelerator.use_seedable_sampler,
        accelerator.non_blocking,
        accelerator.use_stateful_dataloader,
    ]


def scenario_process_properties_of_one_cpu_process():
    accelerator = fresh()
    return [
        str(accelerator.device),
        accelerator.num_processes,
        accelerator.process_index,
        accelerator.local_process_index,
        accelerator.is_main_process,
        accelerator.is_local_main_process,
        accelerator.is_last_process,
        accelerator.use_distributed,
        accelerator.multi_device,
        str(accelerator.distributed_type),
        accelerator.mixed_precision,
    ]
