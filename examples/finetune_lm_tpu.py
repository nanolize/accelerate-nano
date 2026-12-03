# Copyright 2025 The HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.
import argparse

import torch
import torch_xla.runtime as xr
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


# FSDPv2 on XLA requires SPMD mode.
xr.use_spmd()

DEFAULT_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}"
    "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{{ message['content'] }}<|eot_id|>"
    "{% elif message['role'] == 'user' %}"
    "<|start_header_id|>user<|end_header_id|>\n\n{{ message['content'] }}<|eot_id|>"
    "{% elif message['role'] == 'assistant' %}"
    "<|start_header_id|>assistant<|end_header_id|>\n\n{{ message['content'] }}<|eot_id|>"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "<|start_header_id|>assistant<|end_header_id|>\n\n"
    "{% endif %}"
)


def format_dolly(example, tokenizer):
    user_content = example["instruction"]
    if len(example["context"]) > 0:
        user_content += f"\n\nContext: {example['context']}"
    messages = [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": example["response"]},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False)


def train(model_id, dataset):
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        use_cache=False,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        # FSDP places the model.
        device_map=None,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        if model.config.model_type == "llama":
            tokenizer.pad_token = "<|finetune_right_pad_id|>"
        elif tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            raise ValueError(f"Cannot get or guess pad token for model {model_id}.")
    if tokenizer.chat_template is None:
        tokenizer.chat_template = DEFAULT_CHAT_TEMPLATE

    lora_config = LoraConfig(
        r=32,
        lora_alpha=128,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj"],
        task_type="CAUSAL_LM",
    )
    sft_config = SFTConfig(
        # Gradient checkpointing is not supported on TPU.
        gradient_checkpointing=False,
        max_length=1024,
        per_device_train_batch_size=4,
        num_train_epochs=3,
        max_steps=-1,
        output_dir="./output",
        optim="adafactor",
        logging_steps=1,
        # FSDPv2 requires full batches.
        dataloader_drop_last=True,
        dataset_text_field="text",
        packing=True,
        fsdp="full_shard",
        fsdp_config={
            "transformer_layer_cls_to_wrap": [model.model.layers[0].__class__.__name__],
            "xla": True,
            "xla_fsdp_v2": True,
            "xla_fsdp_grad_ckpt": True,
        },
    )
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=sft_config,
        peft_config=lora_config,
        processing_class=tokenizer,
        formatting_func=lambda example: format_dolly(example, tokenizer),
    )
    trainer.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simple example of training script.")
    parser.add_argument("--model_id", "-m", default="meta-llama/Llama-3.2-1B", help="Model id to use for training.")
    parser.add_argument(
        "--dataset_id", "-d", default="databricks/databricks-dolly-15k", help="Dataset id to use for training."
    )
    args = parser.parse_args()
    train(model_id=args.model_id, dataset=load_dataset(args.dataset_id, split="train"))
