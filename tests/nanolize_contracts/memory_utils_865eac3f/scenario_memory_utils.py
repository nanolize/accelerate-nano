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

from accelerate.utils import release_memory as utils_release_memory
from accelerate.utils.memory import clear_device_cache, find_executable_batch_size, release_memory


def run_until_fits(fits_at, message="CUDA out of memory.", **decorator_kwargs):
    seen = []

    def training_function(batch_size):
        seen.append(batch_size)
        if batch_size > fits_at:
            raise RuntimeError(message)
        return batch_size

    wrapped = find_executable_batch_size(training_function, **decorator_kwargs)
    try:
        result = wrapped()
    except Exception as error:
        result = f"{error.__class__.__name__}: {error}"
    return {"result": result, "batch_sizes": seen}


def scenario_default_starting_batch_size_fits_at_once():
    return run_until_fits(fits_at=1000)


def scenario_default_starting_batch_size_reduced_until_one():
    return run_until_fits(fits_at=1)


def scenario_starting_batch_size_1000_fits_at_500():
    return run_until_fits(fits_at=500, starting_batch_size=1000)


def scenario_starting_batch_size_2_never_fits():
    return run_until_fits(fits_at=0, starting_batch_size=2)


def scenario_starting_batch_size_zero():
    return run_until_fits(fits_at=1000, starting_batch_size=0)


def scenario_mps_out_of_memory_message():
    return run_until_fits(fits_at=30, message="MPS backend out of memory", starting_batch_size=40)


def scenario_cudnn_not_supported_message():
    return run_until_fits(fits_at=30, message="cuDNN error: CUDNN_STATUS_NOT_SUPPORTED.", starting_batch_size=40)


def scenario_cpu_allocator_message():
    return run_until_fits(fits_at=30, message="DefaultCPUAllocator: can't allocate memory", starting_batch_size=40)


def scenario_hpu_allocation_failed_message():
    return run_until_fits(
        fits_at=30, message="FATAL ERROR :: MODULE:PT_DEVMEM Allocation failed", starting_batch_size=40
    )


def scenario_out_of_memory_without_trailing_period():
    return run_until_fits(fits_at=30, message="CUDA out of memory", starting_batch_size=40)


def scenario_out_of_memory_without_leading_space():
    return run_until_fits(fits_at=30, message="out of memory.", starting_batch_size=40)


def scenario_cudnn_not_supported_without_trailing_period():
    return run_until_fits(fits_at=30, message="cuDNN error: CUDNN_STATUS_NOT_SUPPORTED", starting_batch_size=40)


def scenario_lowercase_cpu_allocator_message():
    return run_until_fits(fits_at=30, message="defaultcpuallocator: can't allocate memory", starting_batch_size=40)


def scenario_reduce_fn_subtracting_ten():
    state = {"size": 35}

    def subtract_ten():
        state["size"] -= 10
        return state["size"]

    return run_until_fits(fits_at=10, starting_batch_size=35, reduce_batch_size_fn=subtract_ten)


def scenario_reduce_fn_returning_zero():
    return run_until_fits(fits_at=0, starting_batch_size=35, reduce_batch_size_fn=lambda: 0)


def scenario_reduce_fn_raising_value_error():
    def broken_reduce():
        raise ValueError("cannot reduce any further")

    return run_until_fits(fits_at=0, starting_batch_size=35, reduce_batch_size_fn=broken_reduce)


def scenario_decorator_factory_without_arguments():
    seen = []

    @find_executable_batch_size()
    def train(batch_size, name):
        seen.append(batch_size)
        return f"{name}:{batch_size}"

    return [train("first"), train(name="second"), seen]


def scenario_batch_size_passed_explicitly_two_extra_arguments():
    @find_executable_batch_size(starting_batch_size=128)
    def train(batch_size, model, optimizer):
        return batch_size

    return train(128, "the_model", "the_optimizer")


def scenario_batch_size_passed_explicitly_no_other_parameters():
    @find_executable_batch_size(starting_batch_size=128)
    def train(batch_size):
        return batch_size

    return train(128)


def scenario_two_extra_positional_arguments_too_many():
    @find_executable_batch_size(starting_batch_size=128)
    def train(batch_size, model):
        return batch_size

    return train(1, 2, 3)


def scenario_function_with_var_positional_one_argument():
    @find_executable_batch_size(starting_batch_size=6)
    def train(batch_size, *extra):
        return [batch_size, list(extra)]

    return train("one")


def scenario_function_with_var_positional_two_arguments():
    @find_executable_batch_size(starting_batch_size=6)
    def train(batch_size, *extra):
        return [batch_size, list(extra)]

    return train("one", "two")


def scenario_function_with_keyword_only_parameters():
    @find_executable_batch_size(starting_batch_size=6)
    def train(batch_size, *, lr, steps=3):
        return [batch_size, lr, steps]

    return train(lr=0.25)


def scenario_function_without_parameters_called_without_arguments():
    @find_executable_batch_size(starting_batch_size=6)
    def train():
        return "never"

    return train()


def scenario_other_runtime_error_after_two_reductions():
    seen = []

    @find_executable_batch_size(starting_batch_size=50)
    def train(batch_size):
        seen.append(batch_size)
        if batch_size > 41:
            raise RuntimeError("CUDA out of memory.")
        raise RuntimeError(f"shape mismatch at batch size {batch_size} after {len(seen)} attempts")

    return train()


def scenario_out_of_memory_error_with_two_arguments():
    @find_executable_batch_size(starting_batch_size=50)
    def train(batch_size):
        raise RuntimeError("CUDA out of memory.", batch_size)

    return train()


def scenario_memory_error_is_not_reduced():
    @find_executable_batch_size(starting_batch_size=50)
    def train(batch_size):
        raise MemoryError(f"CUDA out of memory. batch size {batch_size}")

    return train()


def scenario_three_calls_with_shrinking_limit():
    limit = {"fits_at": 60}
    seen = []

    @find_executable_batch_size(starting_batch_size=64)
    def train(batch_size):
        seen.append(batch_size)
        if batch_size > limit["fits_at"]:
            raise RuntimeError("CUDA out of memory.")
        return batch_size

    results = [train()]
    limit["fits_at"] = 40
    results.append(train())
    limit["fits_at"] = 1000
    results.append(train())
    return {"results": results, "batch_sizes": seen}


def scenario_call_again_after_reaching_zero():
    seen = []

    @find_executable_batch_size(starting_batch_size=2)
    def train(batch_size):
        seen.append(batch_size)
        raise RuntimeError("CUDA out of memory.")

    outcomes = []
    for _ in range(2):
        try:
            outcomes.append(train())
        except RuntimeError as error:
            outcomes.append(str(error))
    return {"outcomes": outcomes, "batch_sizes": seen}


def scenario_release_memory_no_objects():
    return [release_memory(), utils_release_memory()]


def scenario_release_memory_three_objects():
    return [release_memory(1, "two", [3]), utils_release_memory(1, "two", [3])]


def scenario_release_memory_nested_list_argument():
    nested = [[1, 2], [3]]
    return [release_memory(nested), utils_release_memory(*nested), nested]


def scenario_clear_device_cache_default_and_with_garbage_collection():
    return [clear_device_cache(), clear_device_cache(True), clear_device_cache(garbage_collection=False)]
