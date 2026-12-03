import math
from functools import partial

import evaluate
import torch
from datasets import load_dataset
from torch.distributed.fsdp import FullyShardedDataParallel, MixedPrecision
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from transformers.models.bert import BertLayer

from accelerate import Accelerator, FullyShardedDataParallelPlugin
from accelerate.utils import extract_model_from_parallel, set_seed


MODEL_NAME = "bert-base-cased"
METRIC = evaluate.load("glue", "mrpc")
METRIC_KEYS = {"Accuracy": "accuracy", "F1 score": "f1"}

FSDP_WRAP_POLICY = partial(transformer_auto_wrap_policy, transformer_layer_cls={BertLayer})
FSDP_MIXED_PRECISION = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)


def get_dataloaders(model_name: str, batch_size: int = 16):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    datasets = (
        load_dataset("nyu-mll/glue", "mrpc")
        .map(
            lambda examples: tokenizer(examples["sentence1"], examples["sentence2"], truncation=True),
            batched=True,
            remove_columns=["idx", "sentence1", "sentence2"],
        )
        .rename_column("label", "labels")
    )
    # FP8 needs dimensions that are multiples of 16
    collate_fn = partial(tokenizer.pad, padding="longest", pad_to_multiple_of=16, return_tensors="pt")
    loader = partial(DataLoader, collate_fn=collate_fn, drop_last=True)
    return (
        loader(datasets["train"], shuffle=True, batch_size=batch_size),
        loader(datasets["validation"], shuffle=False, batch_size=16),
    )


def get_training_utilities(model_name: str, batch_size: int = 16, accelerator=None, prepare=True):
    "Returns model, optimizer, prepared train and eval dataloaders and LR scheduler for MRPC; `prepare` is unused."
    if accelerator is None:
        accelerator = Accelerator()
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    dataloaders = get_dataloaders(model_name, batch_size)
    optimizer = AdamW(model.parameters(), lr=0.0001)
    lr_scheduler = get_linear_schedule_with_warmup(
        optimizer=optimizer, num_warmup_steps=100, num_training_steps=len(dataloaders[0]) * 2
    )
    return model, optimizer, *accelerator.prepare(*dataloaders), lr_scheduler


def get_named_parameters(model):
    return dict(extract_model_from_parallel(model).named_parameters())


def evaluate_model(model, dataloader, metric, accelerator=None):
    "Leaves the model in eval mode."
    model.eval()
    for batch in dataloader:
        with torch.no_grad():
            predictions = model(**batch).logits.argmax(dim=-1)
        references = batch["labels"]
        if accelerator is not None and accelerator.num_processes > 1:
            predictions, references = accelerator.gather_for_metrics((predictions, references))
        metric.add_batch(predictions=predictions, references=references)
    return metric.compute()


def train_and_evaluate(model, train_dataloader, eval_dataloader, step, accelerator=None, epochs=1, finalize=None):
    """
    Calls `step(batch)` on every training batch and returns the metrics before and after training. `finalize` runs
    after the last evaluation, before the metrics are checked.
    """
    base = evaluate_model(model, eval_dataloader, METRIC, accelerator)
    model.train()
    for _ in range(epochs):
        for batch in train_dataloader:
            step(batch)
    trained = evaluate_model(model, eval_dataloader, METRIC, accelerator)
    if finalize:
        finalize()
    for name, key in METRIC_KEYS.items():
        assert trained[key] > base[key], (
            f"{name} should be higher for the trained model: {trained[key]} > {base[key]}"
        )
    return base, trained


def train_deepspeed(model, train_dataloader, eval_dataloader, accelerator, update, epochs=1, forward=None):
    """
    `update(loss)` backpropagates and steps; `forward(batch)` replaces the plain model call. Returns the metrics before
    and after training, then the logits and the batch of every step, on CPU.
    """
    model_outputs, data = [], []

    def step(batch):
        outputs = forward(batch) if forward else model(**batch)
        data.append(batch.to("cpu"))
        model_outputs.append(outputs.logits.to("cpu"))
        update(outputs.loss)

    results = train_and_evaluate(model, train_dataloader, eval_dataloader, step, accelerator, epochs, model.destroy)
    return *results, model_outputs, data


def train_distributed_integration(accelerator, epochs=1):
    set_seed(42)
    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = get_training_utilities(
        MODEL_NAME, accelerator=accelerator
    )
    model, optimizer = accelerator.prepare(model, optimizer)

    def step(batch):
        accelerator.backward(model(**batch).loss)
        optimizer.step()
        optimizer.zero_grad()
        lr_scheduler.step()

    return train_and_evaluate(model, train_dataloader, eval_dataloader, step, accelerator, epochs)


def assert_same_results(baseline, integration, prefix=""):
    "Compares the metrics before and after training, the first two items of what the train functions return."
    for base, accelerated in zip(baseline[:2], integration[:2]):
        for name, key in METRIC_KEYS.items():
            assert base[key] == accelerated[key], (
                f"{prefix}{name} should be the same for the baseline and accelerator: "
                f"{base[key]} == {accelerated[key]}"
            )


def to_ddp(model, accelerator):
    index = accelerator.local_process_index
    return DistributedDataParallel(model, device_ids=[index], output_device=index)


def to_fsdp(model, accelerator=None):
    return FullyShardedDataParallel(
        model, use_orig_params=True, mixed_precision=FSDP_MIXED_PRECISION, auto_wrap_policy=FSDP_WRAP_POLICY
    )


def fsdp_plugin():
    return FullyShardedDataParallelPlugin(
        auto_wrap_policy=FSDP_WRAP_POLICY, use_orig_params=True, mixed_precision_policy=FSDP_MIXED_PRECISION
    )


def deepspeed_config(zero_stage, train_batch_size):
    return {
        "train_batch_size": train_batch_size,
        "train_micro_batch_size_per_gpu": 16,
        "gradient_accumulation_steps": 1,
        "zero_optimization": {
            "stage": zero_stage,
            "offload_optimizer": {"device": "none", "nvme_path": None},
            "offload_param": {"device": "none", "nvme_path": None},
            "stage3_gather_16bit_weights_on_model_save": False,
        },
        "gradient_clipping": 1.0,
        "steps_per_print": math.inf,
        "bf16": {"enabled": True},
        "fp16": {"enabled": False},
        "zero_allow_untested_optimizer": True,
    }
