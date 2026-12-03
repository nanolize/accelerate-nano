# Copyright 2024 The HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.
# Additional requirements: flash_attn einops timm webdataset fire tqdm huggingface_hub
import json
import os
import pathlib
import queue
from concurrent.futures import ThreadPoolExecutor

import fire
import torch
import webdataset as wds
from huggingface_hub.utils import insecure_hashlib
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor

from accelerate import PartialState


def main(
    data_path: str,
    output_path: str,
    batch_size: int,
    num_workers: int,
    prompt: str = "<MORE_DETAILED_CAPTION>",
    model_name: str = "microsoft/Florence-2-large",
    max_new_tokens: int = 1024,
    num_beams: int = 3,
):
    output_dir = pathlib.Path(output_path)
    distributed_state = PartialState()
    if distributed_state.is_main_process:
        output_dir.mkdir(exist_ok=True)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map=distributed_state.device,
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True, clean_up_tokenization_spaces=True)

    # Images are stored under the hash of their pixels, so the ones captioned by an earlier run can be skipped.
    existing_hashes = {f.split(".jpg")[0] for f in os.listdir(output_dir) if f.endswith(".jpg")}
    if distributed_state.is_main_process:
        print(f"Existing images found: {len(existing_hashes)}.")

    def preprocess_fn(sample):
        image = sample["jpg"].convert("RGB")
        inputs = processor(text=prompt, images=image, return_tensors="pt")
        return {
            "input_ids": inputs["input_ids"],
            "pixel_values": inputs["pixel_values"],
            "image": image,
            "img_hash": insecure_hashlib.sha1(image.tobytes()).hexdigest(),
            "original_caption": sample["txt"],
        }

    def collate_fn(examples):
        return {
            "input_ids": torch.cat([example["input_ids"] for example in examples]),
            "pixel_values": torch.cat([example["pixel_values"] for example in examples]),
            "images": [example["image"] for example in examples],
            "img_hashes": [example["img_hash"] for example in examples],
            "original_captions": [example["original_caption"] for example in examples],
        }

    dataset = (
        wds.WebDataset(
            data_path,
            handler=wds.warn_and_continue,
            nodesplitter=None,
            shardshuffle=False,
            empty_check=False,
        )
        .decode("pil", handler=wds.warn_and_continue)
        .map(preprocess_fn, handler=wds.warn_and_continue)
    )
    if existing_hashes:
        dataset = dataset.select(lambda sample: sample["img_hash"] not in existing_hashes)
    dataset = dataset.batched(batch_size, partial=False, collation_fn=collate_fn)
    dataloader = wds.WebLoader(
        dataset,
        batch_size=None,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
    )

    def save_results(output_queue: queue.Queue):
        """Writes each queued image as `{hash}.jpg` with a `{hash}_caption.json`, until None is queued."""
        while True:
            try:
                item = output_queue.get(timeout=5)
            except queue.Empty:
                continue
            if item is None:
                break
            original_captions, predictions, images, img_hashes = item
            predicted_captions = processor.batch_decode(predictions, skip_special_tokens=False)
            for caption, pred_caption, image, img_hash in zip(
                original_captions, predicted_captions, images, img_hashes
            ):
                processed_caption = processor.post_process_generation(
                    pred_caption, task=prompt, image_size=(image.width, image.height)
                )[prompt]
                image.save(output_dir.joinpath(f"{img_hash}.jpg"))
                with output_dir.joinpath(f"{img_hash}_caption.json").open("w") as f:
                    json.dump({"original": caption, "predicted": processed_caption}, f, indent=4)

    output_queue = queue.Queue()
    save_thread = ThreadPoolExecutor(max_workers=num_workers)
    save_future = save_thread.submit(save_results, output_queue)

    try:
        for batch_raw in tqdm(dataloader, disable=not distributed_state.is_main_process):
            with distributed_state.split_between_processes(batch_raw) as batch:
                outputs = model.generate(
                    input_ids=batch["input_ids"].to(distributed_state.device),
                    pixel_values=batch["pixel_values"].to(distributed_state.device, model.dtype),
                    max_new_tokens=max_new_tokens,
                    num_beams=num_beams,
                )
                output_queue.put((batch["original_captions"], outputs, batch["images"], batch["img_hashes"]))
    finally:
        output_queue.put(None)
        save_thread.shutdown(wait=True)

    save_future.result()


if __name__ == "__main__":
    fire.Fire(main)
