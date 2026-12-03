import time
from contextlib import nullcontext
from itertools import chain

import torch
from datasets import Dataset, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from accelerate import Accelerator


def get_dataset(tokenizer: AutoTokenizer, seq_len: int, accelerator: Accelerator | None = None) -> Dataset:
    """
    Returns half of the TinyStories train split, packed into shuffled sequences of `seq_len` tokens whose labels are
    the input ids shifted by one token.
    """
    processing_ctx = accelerator.main_process_first if accelerator else nullcontext
    dataset = load_dataset("roneneldan/TinyStories", split="train[:50%]")

    def pack(examples):
        tokens = list(chain.from_iterable(examples["input_ids"]))
        chunks = [tokens[i : i + seq_len + 1] for i in range(0, len(tokens) - seq_len, seq_len + 1)]
        labels = [chunk[1:] for chunk in chunks]
        return {
            "input_ids": [chunk[:-1] for chunk in chunks],
            "shift_labels": labels,
            "position_ids": [torch.arange(seq_len) for _ in chunks],
            "labels": labels,
        }

    with processing_ctx():
        dataset = dataset.map(
            lambda examples: tokenizer(examples["text"], truncation=True, max_length=seq_len),
            batched=True,
            remove_columns=["text"],
        )
    with processing_ctx():
        dataset = dataset.map(pack, batched=True, remove_columns=dataset.column_names, batch_size=1000)

    return dataset.shuffle(seed=42)


def get_model_flops_per_token(model: AutoModelForCausalLM, seq_len: int) -> float:
    "Estimate from the MLP and attention matmuls alone; embeddings, norms and the like are left out."
    cfg = model.config
    head_dim = cfg.hidden_size // cfg.num_attention_heads

    mlp_flops = 18 * cfg.hidden_size * cfg.intermediate_size
    attn_flops = 12 * head_dim * (cfg.num_attention_heads + cfg.num_key_value_heads)
    attn_dotproduct_flops = 12 * cfg.num_attention_heads * head_dim * seq_len
    return (mlp_flops + attn_flops + attn_dotproduct_flops) * cfg.num_hidden_layers


def create_collate_fn():
    def collate_fn(batch):
        input_ids, shift_labels = (
            torch.tensor([item[key] for item in batch], dtype=torch.long) for key in ("input_ids", "shift_labels")
        )
        return {"input_ids": input_ids, "shift_labels": shift_labels, "labels": shift_labels}

    return collate_fn


class PerformanceTracker:
    "Averages throughput over the steps that follow `warmup_steps` steps."

    def __init__(self, warmup_steps: int = 10):
        self.warmup_steps = warmup_steps
        self.reset()

    def reset(self):
        self.start_time = None
        self.num_tokens = 0
        self.is_in_warmup = True
        self.step_count = 0

    def step(self, batch_tokens: int, model_flops_per_token: float | None = None) -> dict:
        """
        Returns `{"warmup_completed": True}` on the last warmup step, nothing before it and the metrics since the
        warmup after it.
        """
        self.step_count += 1

        if self.step_count == self.warmup_steps:
            self.start_time = time.perf_counter()
            self.num_tokens = 0
            self.is_in_warmup = False
            return {"warmup_completed": True}

        if self.is_in_warmup or self.start_time is None:
            return {}

        metrics = {}
        self.num_tokens += batch_tokens
        total_time = time.perf_counter() - self.start_time
        steps = self.step_count - self.warmup_steps
        if total_time > 0 and steps > 0:
            metrics = {
                "tokens_per_second": self.num_tokens / total_time,
                "steps_per_second": steps / total_time,
                "total_tokens": self.num_tokens,
                "total_time": total_time,
                **gpu_memory_usage_all(),
            }
        if model_flops_per_token is not None:
            metrics["tflops_per_device"] = model_flops_per_token * self.num_tokens / (total_time * 1e12)
        return metrics

    def get_print_message(self, metrics: dict, with_memory: bool = False) -> str:
        print_msg = f" | Average steps/s: {metrics['steps_per_second']:.2f} | Average tokens/s: {metrics['tokens_per_second']:.2f} | Average TFLOPS: {metrics['tflops_per_device']:.2f}\n"
        if with_memory:
            print_msg += (
                f"\tMemory (GB): active={metrics['peak_memory_active']:.1f}, "
                f"alloc={metrics['peak_memory_alloc']:.1f}, "
                f"reserved={metrics['peak_memory_reserved']:.1f}"
            )
        return print_msg


def setup_tokenizer(model_id: str) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def gpu_memory_usage_all(device=0):
    "Returns the peak memory of the accelerator `device` since the last call, in GiB, and resets the peaks."
    device_type = torch.accelerator.current_accelerator().type
    device = torch.device(f"{device_type}:{device}")
    torch_device_module = getattr(torch, device_type, torch.cuda)
    gib = 1024**3
    memory_stats = {
        "peak_memory_active": torch_device_module.memory_stats().get("active_bytes.all.peak", 0) / gib,
        "peak_memory_alloc": torch_device_module.max_memory_allocated(device) / gib,
        "peak_memory_reserved": torch_device_module.max_memory_reserved(device) / gib,
    }
    torch_device_module.reset_peak_memory_stats(device)
    return memory_stats
