# Copyright 2025 The HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.
import torch
from datasets import load_dataset
from deepspeed.runtime.utils import move_to_device
from transformers import AutoModelForCausalLM, AutoTokenizer

from accelerate import Accelerator
from accelerate.utils import ParallelismConfig, set_seed
from accelerate.utils.dataclasses import DeepSpeedSequenceParallelConfig


set_seed(42)

# "hf-internal-testing/tiny-random-LlamaForCausalLM" makes for a much faster run.
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
micro_batch_size = 1

parallelism_config = ParallelismConfig(
    sp_backend="deepspeed",
    sp_size=4,
    sp_handler=DeepSpeedSequenceParallelConfig(
        sp_seq_length=256,
        sp_seq_length_is_variable=True,
        sp_attn_implementation="sdpa",
    ),
)

# Pass log_with="wandb" to log into wandb.
accelerator = Accelerator(parallelism_config=parallelism_config)
accelerator.init_trackers(
    project_name="ulysses-accelerate",
    config={},
    init_kwargs={"wandb": dict(entity="yak", name="deepspeed")},
)

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)


def convert(ex):
    texts = tokenizer.apply_chat_template(conversation=ex["messages"], tokenize=False)
    return tokenizer(texts, max_length=256, padding=True, truncation=True)


def collate_fn(batch):
    # Batches hold a single sample.
    input_ids = torch.tensor(batch[0]["input_ids"]).unsqueeze(0)
    return dict(
        input_ids=input_ids,
        position_ids=torch.arange(input_ids.shape[1]).unsqueeze(0),
        labels=input_ids,
        attention_mask=torch.tensor(batch[0]["attention_mask"]).unsqueeze(0),
    )


ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft[:12]")
ds = ds.map(convert, batched=False, remove_columns=["prompt", "prompt_id", "messages"])
dl = torch.utils.data.DataLoader(ds, batch_size=micro_batch_size, collate_fn=collate_fn, drop_last=True, shuffle=False)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)

rank = torch.distributed.get_rank()
if rank == 0:
    print(f"DL orig: {len(dl)} samples")

model, optimizer, dl = accelerator.prepare(model, optimizer, dl)

if rank == 0:
    print(f"DL w/ adapter: {len(dl)} samples")

sp_size = parallelism_config.sp_size if parallelism_config else 1
if sp_size > 1:
    sp_group = accelerator.torch_device_mesh["sp"].get_group()

for iter, batch in enumerate(dl):
    optimizer.zero_grad()

    if rank == 0:
        print(f"batch {iter}: seqlen: {len(batch['input_ids'][0])}")
    batch = move_to_device(batch, model.device)

    # The adapted dataloader adds `shift_labels`, which the model uses for the loss.
    loss = model(**batch).loss

    if sp_size > 1:
        # Each rank holds the loss of its shard of the sequence: average them, weighted by the number of
        # tokens that count for the loss (prompt tokens are labelled -100), keeping the result differentiable.
        losses_per_rank = torch.distributed.nn.functional.all_gather(loss, group=sp_group)
        good_tokens = (batch["shift_labels"] != -100).view(-1).sum()
        good_tokens_per_rank = torch.distributed.nn.functional.all_gather(good_tokens, group=sp_group)
        total_loss = sum(losses_per_rank[r] * good_tokens_per_rank[r] for r in range(sp_size))
        loss = total_loss / max(sum(good_tokens_per_rank), 1)

    if rank == 0:
        accelerator.print(f"{iter}: {loss=}")
    accelerator.log(dict(train_loss=loss, step=iter))

    accelerator.backward(loss)
    optimizer.step()

accelerator.end_training()
