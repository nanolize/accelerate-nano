import gc
import json
import os
import threading
import time

import psutil
import torch

from accelerate import PartialState


MB = 1024 * 1024


class MemoryTracker:
    def __init__(
        self,
        device: torch.device,
        output_directory: str,
        run_name: str,
        save_memory_snapshot: bool,
        log_interval: float = 0.01,
    ):
        """
        Samples the accelerator memory of `device` and the resident memory of the process every `log_interval` seconds
        between `start()` and `stop()`, in MB.

        The main process writes them to `{run_name}_memory_usage.json` in `output_directory`, which is created when
        missing, and with `save_memory_snapshot` the allocator history to `{run_name}_memory_snapshot.pkl` beside it.
        """
        self.log_interval = log_interval
        self.save_memory_snapshot = save_memory_snapshot
        self.output_directory = output_directory
        self.run_name = run_name

        self.timestamps = []
        self.allocated_memory = []
        self.reserved_memory = []
        self.virtual_memory = []

        self.start_time = None
        self.running = False

        self._thread = None
        self._state = PartialState()
        self._process = psutil.Process()
        self._device = device
        self.torch_accelerator_module = getattr(torch, device.type, torch.cuda)

    def _monitor(self):
        self.start_time = time.time()
        while self.running:
            self.allocated_memory.append(self.torch_accelerator_module.memory_allocated(self._device) / MB)
            self.reserved_memory.append(self.torch_accelerator_module.memory_reserved(self._device) / MB)
            self.virtual_memory.append(self._process.memory_info().rss / MB)
            self.timestamps.append(time.time() - self.start_time)
            time.sleep(self.log_interval)

    def start(self):
        gc.collect()
        self.torch_accelerator_module.empty_cache()
        if self.output_directory:
            os.makedirs(self.output_directory, exist_ok=True)
        if self.save_memory_snapshot:
            self.torch_accelerator_module.memory._record_memory_history()

        self.running = True
        self._thread = threading.Thread(target=self._monitor, daemon=True)
        self._thread.start()

    def _output_path(self, suffix):
        return os.path.join(self.output_directory, f"{self.run_name}_memory_{suffix}")

    def stop(self):
        self.running = False
        if self._thread:
            self._thread.join()

        if self._state.is_main_process and self.output_directory:
            if self.save_memory_snapshot:
                self.torch_accelerator_module.memory._dump_snapshot(self._output_path("snapshot.pkl"))
            with open(self._output_path("usage.json"), "w") as f:
                series = ("timestamps", "allocated_memory", "reserved_memory", "virtual_memory")
                json.dump({name: getattr(self, name) for name in series}, f)
        if self.save_memory_snapshot:
            self.torch_accelerator_module.memory._record_memory_history(False)
        self.torch_accelerator_module.empty_cache()

    @property
    def peak_allocated_memory(self):
        return max(self.allocated_memory)

    @property
    def peak_reserved_memory(self):
        return max(self.reserved_memory)
