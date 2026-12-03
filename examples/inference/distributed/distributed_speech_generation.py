# Copyright 2024 The HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.
import json
import os
import pathlib
import queue
from concurrent.futures import ThreadPoolExecutor

import fire
import scipy.io.wavfile
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, VitsModel

from accelerate import PartialState
from accelerate.utils import tqdm


def load_pokemon_data(split: str, max_text_length: int):
    """Non-empty descriptions as {"id", "text" (truncated to `max_text_length`), "original_text"}."""
    ds = load_dataset("svjack/pokemon-blip-captions-en-zh", split=split)
    return [
        {"id": f"pokemon_{idx:06d}", "text": text.strip()[:max_text_length], "original_text": text.strip()}
        for idx, text in enumerate(ds["en_text"])
        if len(text.strip()) > 0
    ]


def preprocess_fn(sample, tokenizer, max_text_length: int):
    inputs = tokenizer(sample["text"], padding=False, truncation=True, max_length=max_text_length, return_tensors="pt")
    return {
        **sample,
        "input_ids": inputs["input_ids"][0].tolist(),
        "attention_mask": inputs["attention_mask"][0].tolist(),
    }


def collate_fn(examples, tokenizer):
    max_length = max(len(example["input_ids"]) for example in examples)

    def padded(key, pad_value):
        return torch.tensor(
            [example[key] + [pad_value] * (max_length - len(example[key])) for example in examples], dtype=torch.long
        )

    return {
        "input_ids": padded("input_ids", tokenizer.pad_token_id),
        "attention_mask": padded("attention_mask", 0),
        "ids": [example["id"] for example in examples],
        "texts": [example["text"] for example in examples],
        "original_texts": [example["original_text"] for example in examples],
    }


def create_dataloader(dataset, batch_size, distributed_state, tokenizer):
    """Tokenizes the samples and returns the collated batches of this process's contiguous share of them."""
    processed = [preprocess_fn(item, tokenizer, max_text_length=200) for item in dataset]

    num_processes = distributed_state.num_processes
    if num_processes > 1:
        chunk_size = len(processed) // num_processes
        start = distributed_state.process_index * chunk_size
        # The last process also takes the remainder.
        end = start + chunk_size if distributed_state.process_index < num_processes - 1 else len(processed)
        processed = processed[start:end]

    return [collate_fn(processed[i : i + batch_size], tokenizer) for i in range(0, len(processed), batch_size)]


def save_results(output_queue: queue.Queue, output_dir: pathlib.Path, sampling_rate: int):
    """Writes each queued waveform as `{id}.wav` with a `{id}_metadata.json`, until None is queued."""
    while True:
        try:
            item = output_queue.get(timeout=5)
        except queue.Empty:
            continue
        if item is None:
            break
        for waveform, file_id, text, original_text in zip(*item):
            scipy.io.wavfile.write(
                output_dir / f"{file_id}.wav", rate=sampling_rate, data=waveform.cpu().float().numpy()
            )
            metadata = {
                "text_used": text,
                "original_text": original_text,
                "model": "facebook/mms-tts-eng",
                "sampling_rate": sampling_rate,
            }
            with (output_dir / f"{file_id}_metadata.json").open("w") as f:
                json.dump(metadata, f, indent=4)


def main(
    output_path: str = "speech_data",
    batch_size: int = 8,
    num_workers: int = 2,
    dataset_split: str = "train",
    model_name: str = "facebook/mms-tts-eng",
    max_text_length: int = 200,
):
    output_dir = pathlib.Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    distributed_state = PartialState()

    model = VitsModel.from_pretrained(
        model_name,
        device_map=distributed_state.device,
        torch_dtype=torch.float32,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    dataset = load_pokemon_data(dataset_split, max_text_length)
    # Samples whose audio already exists are skipped, so an interrupted run can be resumed.
    processed_files = {f.split(".wav")[0] for f in os.listdir(output_dir) if f.endswith(".wav")}
    print(f"Existing audio files found: {len(processed_files)}.")
    dataset = [item for item in dataset if item["id"] not in processed_files]
    distributed_state.print(f"Processing {len(dataset)} Pokemon descriptions")

    batches = create_dataloader(dataset, batch_size, distributed_state, tokenizer)

    output_queue = queue.Queue()
    save_thread = ThreadPoolExecutor(max_workers=num_workers)
    save_future = save_thread.submit(save_results, output_queue, output_dir, model.config.sampling_rate)

    try:
        for batch in tqdm(batches, desc="Generating Pokemon descriptions"):
            with torch.no_grad():
                outputs = model(
                    input_ids=batch["input_ids"].to(distributed_state.device, dtype=torch.long),
                    attention_mask=batch["attention_mask"].to(distributed_state.device, dtype=torch.long),
                ).waveform
                output_queue.put((outputs, batch["ids"], batch["texts"], batch["original_texts"]))
    finally:
        output_queue.put(None)
        save_thread.shutdown(wait=True)

    save_future.result()


if __name__ == "__main__":
    fire.Fire(main)
