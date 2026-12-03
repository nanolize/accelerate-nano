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

"""What the example programs print and exit with for one command line each.

Each function runs one program as ``__main__`` with ``sys.argv`` set.  The width of the terminal is fixed, since the
help is wrapped to it, and no command line here reaches the point where a model or a data set is fetched.
"""

import os
import runpy
import sys
from pathlib import Path


def find_examples():
    for parent in Path(__file__).resolve().parents:
        if (parent / "examples" / "nlp_example.py").is_file():
            return parent / "examples"
    return Path("examples").resolve()


def run(name, *arguments):
    path = find_examples() / name
    saved_argv = sys.argv
    saved_path = list(sys.path)
    saved_utils = sys.modules.pop("utils", None)
    saved_columns = os.environ.get("COLUMNS")
    os.environ["COLUMNS"] = "100"
    sys.argv = [str(path)] + list(arguments)
    if "torch_native_parallelism" in name:
        # ``python program.py`` puts the folder of the program first on the path: its helper module is there
        sys.path.insert(0, str(path.parent))
    try:
        runpy.run_path(str(path), run_name="__main__")
    finally:
        sys.argv = saved_argv
        sys.path[:] = saved_path
        sys.modules.pop("utils", None)
        if saved_utils is not None:
            sys.modules.update(utils=saved_utils)
        if saved_columns is None:
            os.environ.pop("COLUMNS", None)
        else:
            os.environ["COLUMNS"] = saved_columns


# the help of every program


def scenario_nlp_example_help():
    run("nlp_example.py", "--help")


def scenario_cv_example_help():
    run("cv_example.py", "--help")


def scenario_complete_nlp_example_help():
    run("complete_nlp_example.py", "--help")


def scenario_complete_cv_example_help():
    run("complete_cv_example.py", "--help")


def scenario_automatic_gradient_accumulation_help():
    run("by_feature/automatic_gradient_accumulation.py", "--help")


def scenario_checkpointing_help():
    run("by_feature/checkpointing.py", "--help")


def scenario_cross_validation_help():
    run("by_feature/cross_validation.py", "--help")


def scenario_ddp_hook_program_help():
    run("by_feature/ddp_comm_hook.py", "--help")


def scenario_early_stopping_help():
    run("by_feature/early_stopping.py", "--help")


def scenario_fsdp_with_peak_mem_tracking_help():
    run("by_feature/fsdp_with_peak_mem_tracking.py", "--help")


def scenario_gradient_accumulation_help():
    run("by_feature/gradient_accumulation.py", "--help")


def scenario_gradient_accumulation_for_autoregressive_models_help():
    run("by_feature/gradient_accumulation_for_autoregressive_models.py", "--help")


def scenario_local_sgd_help():
    run("by_feature/local_sgd.py", "--help")


def scenario_memory_help():
    run("by_feature/memory.py", "--help")


def scenario_multi_process_metrics_help():
    run("by_feature/multi_process_metrics.py", "--help")


def scenario_profiler_help():
    run("by_feature/profiler.py", "--help")


def scenario_schedule_free_help():
    run("by_feature/schedule_free.py", "--help")


def scenario_tracking_help():
    run("by_feature/tracking.py", "--help")


def scenario_nd_parallel_help():
    run("torch_native_parallelism/nd_parallel.py", "--help")


def scenario_nd_parallel_trainer_help():
    run("torch_native_parallelism/nd_parallel_trainer.py", "--help")


# command lines that a program refuses


def scenario_nlp_example_positional_argument():
    run("nlp_example.py", "train")


def scenario_nlp_example_abbreviated_option_mixed():
    run("nlp_example.py", "--mixed", "fp16", "--bogus")


def scenario_nlp_example_mixed_precision_given_twice_last_invalid():
    run("nlp_example.py", "--mixed_precision", "fp16", "--mixed_precision", "half")


def scenario_nlp_example_mixed_precision_upper_case():
    run("nlp_example.py", "--mixed_precision", "FP16")


def scenario_nlp_example_two_unknown_options():
    run("nlp_example.py", "--cpu", "--gpu", "--tpu")


def scenario_cv_example_no_arguments():
    run("cv_example.py")


def scenario_cv_example_data_dir_without_value():
    run("cv_example.py", "--data_dir")


def scenario_complete_cv_example_fp16_with_value():
    run("complete_cv_example.py", "--data_dir", "nowhere", "--fp16=yes")


def scenario_complete_cv_example_no_arguments():
    run("complete_cv_example.py")


def scenario_complete_nlp_example_checkpointing_steps_words():
    run("complete_nlp_example.py", "--cpu", "--checkpointing_steps", "every epoch")


def scenario_complete_nlp_example_checkpointing_steps_epochs_plural():
    run("complete_nlp_example.py", "--cpu", "--checkpointing_steps", "epochs")


def scenario_complete_cv_example_checkpointing_steps_signed_number():
    run("complete_cv_example.py", "--cpu", "--data_dir", "nowhere", "--checkpointing_steps=+5")


def scenario_checkpointing_checkpointing_steps_with_spaces():
    run("by_feature/checkpointing.py", "--cpu", "--checkpointing_steps", " 10 ")


def scenario_checkpointing_checkpointing_steps_hexadecimal():
    run("by_feature/checkpointing.py", "--cpu", "--checkpointing_steps", "0x10")


def scenario_cross_validation_num_folds_float():
    run("by_feature/cross_validation.py", "--num_folds", "3.0")


def scenario_cross_validation_num_folds_without_value():
    run("by_feature/cross_validation.py", "--num_folds")


def scenario_ddp_hook_program_unknown_hook_top_k():
    run("by_feature/ddp_comm_hook.py", "--ddp_comm_hook", "top_k")


def scenario_ddp_hook_program_wrapper_power_sgd():
    run("by_feature/ddp_comm_hook.py", "--ddp_comm_hook", "power_sgd", "--ddp_comm_wrapper", "power_sgd")


def scenario_fsdp_with_peak_mem_tracking_no_arguments():
    run("by_feature/fsdp_with_peak_mem_tracking.py")


def scenario_fsdp_with_peak_mem_tracking_model_name_without_value():
    run("by_feature/fsdp_with_peak_mem_tracking.py", "--model_name_or_path")


def scenario_gradient_accumulation_steps_word():
    run("by_feature/gradient_accumulation.py", "--gradient_accumulation_steps", "two")


def scenario_autoregressive_per_device_batch_size_word():
    run("by_feature/gradient_accumulation_for_autoregressive_models.py", "--per_device_batch_size", "big")


def scenario_local_sgd_steps_none():
    run("by_feature/local_sgd.py", "--local_sgd_steps", "None")


def scenario_profiler_record_shapes_with_value():
    run("by_feature/profiler.py", "--record_shapes=true")


def scenario_profiler_output_trace_dir_without_value():
    run("by_feature/profiler.py", "--output_trace_dir")


def scenario_tracking_project_dir_without_value():
    run("by_feature/tracking.py", "--with_tracking", "--project_dir")


def scenario_nd_parallel_tp_size_word():
    run("torch_native_parallelism/nd_parallel.py", "--tp-size", "two")


def scenario_nd_parallel_underscore_option_name():
    run("torch_native_parallelism/nd_parallel.py", "--tp_size", "2")


def scenario_nd_parallel_trainer_sequence_length_float():
    run("torch_native_parallelism/nd_parallel_trainer.py", "--sequence-length", "4096.0")


def scenario_nd_parallel_trainer_device_type_without_value():
    run("torch_native_parallelism/nd_parallel_trainer.py", "--device-type")
