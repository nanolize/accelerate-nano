# Copyright 2024 The HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from accelerate import PartialState
from accelerate.utils import gather_object


distributed_state = PartialState()

model_name = "microsoft/phi-2"
model = AutoModelForCausalLM.from_pretrained(
    model_name, device_map=distributed_state.device, torch_dtype=torch.float16
)
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

prompts = [
    "I would like to",
    "hello how are you",
    "what is going on",
    "roses are red and",
    "welcome to the hotel",
]
batch_size = 2
# Multiples of 8 suit some hardware better: https://github.com/huggingface/tokenizers/issues/991
pad_to_multiple_of = 8

# Generation needs the padding on the left.
padding_side_default = tokenizer.padding_side
tokenizer.padding_side = "left"
tokenized_prompts = [
    tokenizer(prompts[i : i + batch_size], padding=True, pad_to_multiple_of=pad_to_multiple_of, return_tensors="pt")
    for i in range(0, len(prompts), batch_size)
]
tokenizer.padding_side = padding_side_default

completions_per_process = []
# apply_padding repeats the last batch so that every process gets the same number of them, which lets us gather.
with distributed_state.split_between_processes(tokenized_prompts, apply_padding=True) as batched_prompts:
    for batch in batched_prompts:
        batch = batch.to(distributed_state.device)
        outputs = model.generate(**batch, max_new_tokens=20)
        completions_per_process.extend(tokenizer.batch_decode(outputs, skip_special_tokens=True))

# Strings are gathered with gather_object; the slice drops the duplicates that apply_padding produced.
completions = gather_object(completions_per_process)[: len(prompts)]

distributed_state.print(completions)
distributed_state.destroy_process_group()
