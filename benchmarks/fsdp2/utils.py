import argparse
from itertools import chain
from types import MethodType

import torch
from datasets import load_dataset
from measure_utils import MemoryTracker
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer

from accelerate import Accelerator, FullyShardedDataParallelPlugin
from accelerate.state import AcceleratorState, is_initialized
from accelerate.utils import convert_outputs_to_fp32, set_seed


SEED = 421


def release_optimizer_params(model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> list[list[str]]:
    """
    Makes the optimizer hold empty placeholders instead of the parameters of the model, so that `fully_shard` allocates
    new memory for the sharded parameters instead of reusing the original addresses.

    Returns the parameter names of each param group, for `restore_optimizer_params` once the model is sharded.
    """
    names = {param: name for name, param in model.named_parameters()}
    group_names = []
    for group in optimizer.param_groups:
        group_names.append([names[param] for param in group["params"]])
        group["params"] = [torch.empty_like(param) for param in group["params"]]
    return group_names


def restore_optimizer_params(
    model: torch.nn.Module, optimizer: torch.optim.Optimizer, group_names: list[list[str]]
):
    sharded = dict(model.named_parameters())
    for group, names in zip(optimizer.param_groups, group_names):
        group["params"] = [sharded[name] for name in names]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, help="Directory to save the benchmarking results.")
    parser.add_argument(
        "--save_memory_snapshot",
        action="store_true",
        help="If True, `torch.cuda.memory._dump_snapshot` will be used to additionally save the memory trace.",
    )
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size for the training loop.")
    parser.add_argument(
        "--block_size", type=int, default=128, help="The maximum sequence length to use with the model."
    )
    parser.add_argument("--dataset_fraction", type=float, default=1.0, help="Fraction of the dataset to use.")
    return parser.parse_args()


def prepare_dataloader(tokenizer, args, accelerator: Accelerator) -> DataLoader:
    dataset = load_dataset("tiny_shakespeare", split="train", trust_remote_code=True)
    dataset = dataset.map(lambda examples: tokenizer(examples["text"]), batched=True, remove_columns=["text"])

    block_size = min(tokenizer.model_max_length, args.block_size)

    def group_texts(examples):
        "Splits the concatenated examples into blocks of `block_size` tokens, dropping the remainder."
        joined = {key: list(chain.from_iterable(values)) for key, values in examples.items()}
        end = len(next(iter(joined.values()))) // block_size * block_size
        blocks = {
            key: [tokens[i : i + block_size] for i in range(0, end, block_size)] for key, tokens in joined.items()
        }
        blocks["labels"] = blocks["input_ids"].copy()
        return blocks

    dataset = dataset.map(group_texts, batched=True)
    dataset = dataset.select(range(int(len(dataset) * args.dataset_fraction)))
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        collate_fn=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    return accelerator.prepare(dataloader)


def get_model(model_name: str):
    # In fp32, as Accelerate upcasts the parameters to fp32 and the runs would not match otherwise
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True, torch_dtype=torch.float32)
    return AutoModelForCausalLM.from_config(config)


def get_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def start_run(args, config: dict, accelerator: Accelerator, run_name: str):
    "Returns the train dataloader, a memory tracker that is already running and the model."
    set_seed(SEED)
    train_dataloader = prepare_dataloader(get_tokenizer(config["model_name"]), args, accelerator)
    memory_tracker = MemoryTracker(accelerator.device, args.output_dir, run_name, args.save_memory_snapshot)
    memory_tracker.start()
    return train_dataloader, memory_tracker, get_model(config["model_name"])


def prepare_torch(
    args, config: dict, post_shard_optimizer: bool = False, apply_optimizer_fix: bool = False
) -> tuple[torch.nn.Module, torch.optim.Optimizer, DataLoader, Accelerator, MemoryTracker]:
    accelerator = Accelerator(mixed_precision="bf16")
    run_name = "torch_optimizer_after_fsdp"
    if not post_shard_optimizer:
        run_name = f"torch_optimizer_before_fsdp_{'fixed' if apply_optimizer_fix else 'not_fixed'}"
    train_dataloader, memory_tracker, model = start_run(args, config, accelerator, run_name)

    if not post_shard_optimizer:
        optimizer = AdamW(model.parameters(), lr=config["learning_rate"])
        if apply_optimizer_fix:
            group_names = release_optimizer_params(model, optimizer)

    mp_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, output_dtype=torch.bfloat16
    )
    for module in model.modules():
        if isinstance(module, Qwen2DecoderLayer):
            fully_shard(module, mp_policy=mp_policy)
    fully_shard(model, mp_policy=mp_policy)

    # Same forward as Accelerate gives a model: under autocast, with outputs converted to fp32
    autocast = torch.autocast(device_type=accelerator.device.type, dtype=torch.bfloat16)
    model.forward = MethodType(convert_outputs_to_fp32(autocast(model.forward.__func__)), model)

    if post_shard_optimizer:
        optimizer = AdamW(model.parameters(), lr=config["learning_rate"])
    elif apply_optimizer_fix:
        restore_optimizer_params(model, optimizer, group_names)

    return model, optimizer, train_dataloader, accelerator, memory_tracker


def prepare_accelerate(
    args, config: dict
) -> tuple[torch.nn.Module, torch.optim.Optimizer, DataLoader, Accelerator, MemoryTracker]:
    if is_initialized():
        AcceleratorState._reset_state(True)

    fsdp_plugin = FullyShardedDataParallelPlugin(
        fsdp_version=2,
        auto_wrap_policy="transformer_based_wrap",
        transformer_cls_names_to_wrap=["Qwen2DecoderLayer"],
    )
    accelerator = Accelerator(fsdp_plugin=fsdp_plugin, mixed_precision="bf16")
    train_dataloader, memory_tracker, model = start_run(args, config, accelerator, "accelerate")
    optimizer = AdamW(model.parameters(), lr=config["learning_rate"])
    model, optimizer = accelerator.prepare(model, optimizer)

    return model, optimizer, train_dataloader, accelerator, memory_tracker
