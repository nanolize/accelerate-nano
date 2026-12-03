# Copyright 2025 The HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.
import json
import os
import pathlib
import queue
import time
from concurrent.futures import ThreadPoolExecutor

import av
import fire
import numpy as np
import torch
from huggingface_hub import snapshot_download
from tqdm import tqdm
from transformers import LlavaNextVideoForConditionalGeneration, LlavaNextVideoProcessor

from accelerate import PartialState


START_TIME = time.strftime("%Y%m%d_%H%M%S")
DTYPE_MAP = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def save_results(output_queue: queue.Queue, output_dir: pathlib.Path):
    """Writes each queued (prompt, video, generated_text) as JSON to `example_{n}`, until None is queued."""
    count = 0
    while True:
        try:
            item = output_queue.get(timeout=5)
        except queue.Empty:
            continue
        if item is None:
            break
        prompt, video, generated_text = item
        with open(os.path.join(output_dir, f"example_{count}"), "w") as f:
            json.dump({"prompt": prompt, "video": video, "generated_text": generated_text}, f, indent=4)
        count += 1


def get_batches(processed_videos, batch_size):
    return [processed_videos[i : i + batch_size] for i in range(0, len(processed_videos), batch_size)]


def read_video_pyav(container, indices):
    """Decodes the frames at `indices` (sorted) into an array of shape (num_frames, height, width, 3)."""
    frames = []
    container.seek(0)
    for i, frame in enumerate(container.decode(video=0)):
        if i > indices[-1]:
            break
        if i >= indices[0] and i in indices:
            frames.append(frame)
    return np.stack([x.to_ndarray(format="rgb24") for x in frames])


def get_video_paths(video_dir):
    """Recursively lists the video files of the directory."""
    video_extensions = (".mp4", ".avi", ".mov", ".mkv")
    return [
        os.path.join(root, file)
        for root, _, files in os.walk(video_dir)
        for file in files
        if file.lower().endswith(video_extensions)
    ]


def process_videos(video_paths, processor, prompt, frames_per_video):
    """Returns the model inputs for `frames_per_video` evenly spaced frames of each video, skipping unreadable ones."""
    batch_inputs = []
    for video_path in video_paths:
        try:
            with av.open(video_path) as container:
                total_frames = container.streams.video[0].frames
                indices = np.arange(0, total_frames, total_frames / frames_per_video).astype(int)
                clip = read_video_pyav(container, indices)
                processed = processor(text=prompt, videos=clip, return_tensors="pt")
                batch_inputs.append(
                    {
                        "input_ids": processed["input_ids"],
                        "pixel_values_videos": processed["pixel_values_videos"],
                        "video": video_path,
                    }
                )
        except Exception as e:
            print(f"Error processing video {video_path}: {str(e)}")
    return batch_inputs


def main(
    model_name: str = "llava-hf/LLaVA-NeXT-Video-7B-hf",
    save_dir: str = "./evaluation/examples",
    prompt: str = "USER: <video>\nGenerate caption ASSISTANT:",
    frames_per_video: int = 8,
    max_new_tokens: int = 100,
    batch_size: int = 4,
    dtype: str = "fp16",
    num_workers: int = 1,
    low_mem: bool = True,
):
    distributed_state = PartialState()

    processor = LlavaNextVideoProcessor.from_pretrained(model_name)
    model = LlavaNextVideoForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=DTYPE_MAP[dtype], low_cpu_mem_usage=low_mem, device_map=distributed_state.device
    )

    if distributed_state.is_main_process:
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
            print(f"Directory '{save_dir}' created successfully.")
        else:
            print(f"Directory '{save_dir}' already exists.")

    videos_dir = snapshot_download(repo_id="malterei/LLaVA-Video-small-swift", repo_type="dataset")
    processed_videos = process_videos(get_video_paths(videos_dir), processor, prompt, frames_per_video)
    batches = get_batches(processed_videos, batch_size)

    output_queue = queue.Queue()
    save_thread = ThreadPoolExecutor(max_workers=num_workers)
    save_future = save_thread.submit(save_results, output_queue, save_dir)
    for batch_raw in tqdm(batches):
        try:
            with distributed_state.split_between_processes(batch_raw) as batched_inputs:
                for batch in batched_inputs:
                    output = model.generate(
                        input_ids=batch["input_ids"].to(distributed_state.device),
                        pixel_values_videos=batch["pixel_values_videos"].to(distributed_state.device, model.dtype),
                        max_new_tokens=max_new_tokens,
                    )
                    generated_text = processor.batch_decode(output, skip_special_tokens=True)
                    output_queue.put((prompt, batch["video"], generated_text))
        finally:
            output_queue.put(None)
            save_thread.shutdown(wait=True)

    save_future.result()
    distributed_state.destroy_process_group()


if __name__ == "__main__":
    fire.Fire(main)
