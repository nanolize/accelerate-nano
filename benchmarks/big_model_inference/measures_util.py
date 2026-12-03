import gc
import threading
import time

import psutil
import torch

from accelerate.test_utils.testing import get_backend


torch_device_type, _, _ = get_backend()
torch_accelerator_module = getattr(torch, torch_device_type, torch.cuda)

MIB = 2**20


class PeakCPUMemory:
    "Polls the resident memory of the process from a thread, without sleeping so that no peak is missed."

    def __init__(self):
        self.process = psutil.Process()
        self.peak_monitoring = False

    def peak_monitor(self):
        self.cpu_memory_peak = self.process.memory_info().rss
        while self.peak_monitoring:
            self.cpu_memory_peak = max(self.cpu_memory_peak, self.process.memory_info().rss)

    def start(self):
        self.peak_monitoring = True
        self.thread = threading.Thread(target=self.peak_monitor, daemon=True)
        self.thread.start()

    def stop(self):
        self.peak_monitoring = False
        self.thread.join()
        return self.cpu_memory_peak


cpu_peak_tracker = PeakCPUMemory()


def _memory_in_use():
    'Bytes in use after freeing what can be: "cpu" for the process, the index of each accelerator device for it.'
    gc.collect()
    torch_accelerator_module.empty_cache()
    memory = {"cpu": psutil.Process().memory_info().rss}
    for i in range(torch_accelerator_module.device_count()):
        memory[str(i)] = torch_accelerator_module.memory_allocated(i)
    return memory


def start_measure():
    measures = {"time": time.time(), **_memory_in_use()}
    cpu_peak_tracker.start()
    torch_accelerator_module.reset_peak_memory_stats()
    return measures


def end_measure(start_measures):
    "Returns the seconds elapsed and the memory gained since `start_measures`, in MiB."
    elapsed = time.time() - start_measures["time"]
    measures = {key: (value - start_measures[key]) / MIB for key, value in _memory_in_use().items()}
    measures["time"] = elapsed
    measures["cpu-peak"] = (cpu_peak_tracker.stop() - start_measures["cpu"]) / MIB
    for i in range(torch_accelerator_module.device_count()):
        peak = torch_accelerator_module.max_memory_allocated(i)
        measures[f"{i}-peak"] = (peak - start_measures[str(i)]) / MIB
    return measures


def log_measures(measures, description):
    print(f"{description}:")
    print(f"- Time: {measures['time']:.2f}s")
    for i in range(torch_accelerator_module.device_count()):
        print(f"- {torch_device_type} {i} allocated: {measures[str(i)]:.2f}MiB")
        print(f"- {torch_device_type} {i} peak: {measures[f'{i}-peak']:.2f}MiB")
    print(f"- CPU RAM allocated: {measures['cpu']:.2f}MiB")
    print(f"- CPU RAM peak: {measures['cpu-peak']:.2f}MiB")
