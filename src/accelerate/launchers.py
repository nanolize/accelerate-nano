import os
import sys
import tempfile
from dataclasses import fields

import torch

from .state import AcceleratorState, PartialState
from .utils import (
    PrecisionType,
    PrepareForLaunch,
    are_libraries_initialized,
    check_cuda_p2p_ib_support,
    get_current_device_type,
    get_gpu_info,
    get_torch_accelerator_backend,
    is_rocm_available,
    patch_environment,
)


def test_launch():
    _ = PartialState()


def notebook_launcher(
    function,
    args=(),
    num_processes=None,
    mixed_precision="no",
    use_port="29500",
    master_addr="127.0.0.1",
    node_rank=0,
    num_nodes=1,
    rdzv_backend="static",
    rdzv_endpoint="",
    rdzv_conf=None,
    rdzv_id="none",
    max_restarts=0,
    monitor_interval=0.1,
    log_line_prefix_template=None,
):
    in_kaggle = any(key.startswith("KAGGLE") for key in os.environ)
    in_colab = (
        not in_kaggle
        and "IPython" in sys.modules
        and "google.colab" in str(sys.modules["IPython"].get_ipython())
    )

    try:
        mixed_precision = PrecisionType(mixed_precision.lower())
    except ValueError:
        raise ValueError(f"Unknown mixed_precision mode: {mixed_precision}. Choose between {PrecisionType.list()}.")

    if (in_colab or in_kaggle) and (
        os.environ.get("TPU_NAME", None) is not None or os.environ.get("PJRT_DEVICE", "") == "TPU"
    ):
        import torch_xla.distributed.xla_multiprocessing as xmp

        if len(AcceleratorState._shared_state) > 0:
            raise ValueError(
                "To train on TPU in Colab or Kaggle Kernel, the `Accelerator` should only be initialized inside "
                "your training function. Restart your notebook and make sure no cells initializes an "
                "`Accelerator`."
            )
        launcher = PrepareForLaunch(function, distributed_type="XLA")
        print("Launching a training on TPU cores.")
        xmp.spawn(launcher, args=args, start_method="fork")
        return

    if in_colab and (not torch.cuda.is_available() or get_gpu_info()[1] < 2):
        print(f"Launching training on one {'GPU' if torch.cuda.is_available() else 'CPU'}.")
        function(*args)
        return

    if num_processes is None:
        raise ValueError(
            "You have to specify the number of devices you would like to use, add `num_processes=...` to your call."
        )
    if node_rank >= num_nodes:
        raise ValueError("The node_rank must be less than the number of nodes.")

    if num_processes <= 1:
        device_type, _ = get_torch_accelerator_backend()
        if device_type == "mps":
            os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
            print("Launching training on MPS.")
        elif device_type is not None:
            print(f"Launching training on one {'GPU' if device_type == 'cuda' else device_type.upper()}.")
        else:
            print("Launching training on CPU.")
        function(*args)
        return

    from torch.distributed.launcher.api import LaunchConfig, elastic_launch
    from torch.multiprocessing import start_processes
    from torch.multiprocessing.spawn import ProcessRaisedException

    if len(AcceleratorState._shared_state) > 0:
        raise ValueError(
            "To launch a multi-device training from your notebook, the `Accelerator` should only be initialized "
            "inside your training function. Restart your notebook and make sure no cells initializes an "
            "`Accelerator`."
        )
    # Libraries that initialize the device when they are imported, which a forked process cannot survive.
    problematic_imports = are_libraries_initialized("bitsandbytes")
    if len(problematic_imports) > 0:
        err = (
            "Could not start distributed process. Libraries known to initialize device upon import have been "
            "imported already. Please keep these imports inside your training function to try and help with this:"
        )
        for lib_name in problematic_imports:
            err += f"\n\t* `{lib_name}`"
        raise RuntimeError(err)

    # What torch.distributed reads in every process; the launcher sets the per-process variables.
    patched_env = dict(
        nproc=num_processes,
        node_rank=node_rank,
        world_size=num_nodes * num_processes,
        master_addr=master_addr,
        master_port=use_port,
        accelerate_mixed_precision=mixed_precision.value,
    )
    if not check_cuda_p2p_ib_support():
        patched_env["nccl_p2p_disable"] = "1"
        patched_env["nccl_ib_disable"] = "1"

    with patch_environment(**patched_env):
        # Found without initializing a device, which would break the fork.
        device_type, distributed_type = get_current_device_type()
        device_name = device_type.upper()
        reinitialized = f"Cannot re-initialize {device_name} in forked subprocess"
        advice = (
            "This likely stems from an outside import causing issues once the `notebook_launcher()` is called. "
            "Please review your imports and test them when running the `notebook_launcher()` to identify "
            f"which one is problematic and causing {device_name} to be initialized."
        )
        # The XPU and ROCm runtimes are initialized in the parent process and do not survive a fork.
        start_method = "spawn" if device_type == "xpu" or is_rocm_available() else "fork"

        if os.environ.get("ACCELERATE_DEBUG_MODE", "false").lower() == "true":
            # A trial launch, to tell an unstable environment from a failing training function.
            launcher = PrepareForLaunch(test_launch, distributed_type=distributed_type)
            try:
                start_processes(launcher, args=(), nprocs=num_processes, start_method=start_method)
            except ProcessRaisedException as e:
                err = "An issue was found when verifying a stable environment for the notebook launcher."
                if reinitialized in e.args[0]:
                    raise RuntimeError(f"{err}{advice}") from e
                raise RuntimeError(f"{err} The following error was raised: {e}") from e

        launcher = PrepareForLaunch(function, distributed_type=distributed_type)
        print(f"Launching training on {num_processes} {device_name}s.")
        try:
            if rdzv_conf is None:
                rdzv_conf = {}
            if rdzv_backend == "static":
                rdzv_conf["rank"] = node_rank
                if not rdzv_endpoint:
                    rdzv_endpoint = f"{master_addr}:{use_port}"
            launch_config_kwargs = dict(
                min_nodes=num_nodes,
                max_nodes=num_nodes,
                nproc_per_node=num_processes,
                run_id=rdzv_id,
                rdzv_endpoint=rdzv_endpoint,
                rdzv_backend=rdzv_backend,
                rdzv_configs=rdzv_conf,
                max_restarts=max_restarts,
                monitor_interval=monitor_interval,
                start_method=start_method,
                log_line_prefix_template=log_line_prefix_template,
            )
            # Where the config has NUMA options, it is built with a valid value and the binding is then removed.
            has_numa_options = any(field.name == "numa_options" for field in fields(LaunchConfig))
            if has_numa_options:
                from torch.numa.binding import AffinityMode, NumaOptions

                launch_config_kwargs["numa_options"] = NumaOptions(AffinityMode.NODE)
            launch_config = LaunchConfig(**launch_config_kwargs)
            if has_numa_options:
                launch_config.numa_options = None
            elastic_launch(config=launch_config, entrypoint=function)(*args)
        except ProcessRaisedException as e:
            if reinitialized in e.args[0]:
                raise RuntimeError(
                    f"{device_name} has been initialized before the `notebook_launcher` could create a forked subprocess. "
                    f"{advice}"
                ) from e
            raise RuntimeError(f"An issue was found when launching the training: {e}") from e


def debug_launcher(function, args=(), num_processes=2):
    """Runs `function(*args)` in `num_processes` CPU processes joined in a gloo process group."""
    from torch.multiprocessing import start_processes

    with tempfile.NamedTemporaryFile() as tmp_file:
        # gloo picks its interface by host name, which is unreliable on CI: loopback is used.
        with patch_environment(
            world_size=num_processes,
            master_addr="127.0.0.1",
            master_port="29500",
            accelerate_mixed_precision="no",
            accelerate_debug_rdv_file=tmp_file.name,
            accelerate_use_cpu="yes",
            gloo_socket_ifname="lo",
        ):
            launcher = PrepareForLaunch(function, debug=True)
            start_processes(launcher, args=args, nprocs=num_processes, start_method="fork")
