import argparse
import time

import torch
import transformers
from measures_util import end_measure, log_measures, start_measure
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

from accelerate.utils import compute_module_sizes


DEFAULT_MODELS = {
    "gpt-j-6b": {"is_causal": True, "model": "sgugger/sharded-gpt-j-6B", "tokenizer": "EleutherAI/gpt-j-6B"},
    "gpt-neox": {"is_causal": True, "model": "EleutherAI/gpt-neox-20b"},
    "opt": {"is_causal": True, "model": "facebook/opt-30b"},
    "T0pp": {"is_causal": False, "model": "bigscience/T0pp", "model_revision": "sharded"},
}

PROMPTS = [
    "Hello, my name is",
    "Are unicorns real? Unicorns are",
    "For the first time in several years,",
    "My name is Julien and I am",
    "The goal of life is",
    "Whenever I'm sad, I like to",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Run and time generations on a big model using Accelerate.")
    parser.add_argument("model_name", help="The name of the model to try.")
    parser.add_argument("--tokenizer_name", help="The name of the tokenizer (if different from the model.")
    parser.add_argument("--is_causal", type=bool, help="Whether or not the model is causal.")
    parser.add_argument("--model_revision", help="The revision to use for the model checkpoint.")
    parser.add_argument("--torch_dtype", help="The dtype for the model.")
    parser.add_argument("--disk_offload", action="store_true")
    args = parser.parse_args()

    known = DEFAULT_MODELS.get(args.model_name, {})
    args.model_name = known.get("model", args.model_name)
    if args.is_causal is None:
        args.is_causal = known.get("is_causal")
    if args.is_causal is None:
        raise ValueError("Could not infer the default for `--is_causal`, pass either True or False for it.")
    if args.tokenizer_name is None:
        args.tokenizer_name = known.get("tokenizer", args.model_name)
    if args.model_revision is None:
        args.model_revision = known.get("model_revision", "main")
    return args


def main():
    transformers.utils.logging.set_verbosity_error()
    args = parse_args()

    if args.torch_dtype is None:
        torch_dtype = getattr(AutoConfig.from_pretrained(args.model_name), "torch_dtype", torch.float32)
    else:
        torch_dtype = getattr(torch, args.torch_dtype)
    kwargs = {"torch_dtype": torch_dtype, "revision": args.model_revision}
    if args.disk_offload:
        kwargs.update(offload_folder="tmp_offload", offload_state_dict=True)
    model_cls = AutoModelForCausalLM if args.is_causal else AutoModelForSeq2SeqLM

    start_measures = start_measure()
    model = model_cls.from_pretrained(args.model_name, device_map="auto", **kwargs)
    log_measures(end_measure(start_measures), "Model loading")

    module_sizes = compute_module_sizes(model)
    device_sizes = {}
    for module, device in model.hf_device_map.items():
        device_sizes[device] = device_sizes.get(device, 0) + module_sizes[module]
    print("\nTheoretical use:")
    print("\n".join(f"- {device}: {size // 2**20}MiB" for device, size in device_sizes.items()))

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)

    start_measures = start_measure()
    generations = []
    for prompt in PROMPTS:
        input_ids = tokenizer(prompt, return_tensors="pt").to(0)["input_ids"]
        prompt_tokens = input_ids[0].tolist()
        num_prompt_tokens = len(prompt_tokens)
        start = time.time()
        outputs = model.generate(input_ids)
        generation_time = time.time() - start
        outputs = outputs[0].tolist()
        num_gen_tokens = len(outputs)
        # Causal models repeat the prompt in front of what they generate
        if outputs[:num_prompt_tokens] == prompt_tokens:
            num_gen_tokens -= num_prompt_tokens
        generations.append((generation_time, num_gen_tokens))

        text_out = tokenizer.decode(outputs, skip_special_tokens=True)
        print(f"Prompt: {prompt}\nGeneration {text_out}\nIn {generation_time:.2f}s for {num_gen_tokens} tokens\n")
    log_measures(end_measure(start_measures), "Model generation")

    times_per_token = [seconds / tokens for seconds, tokens in generations]
    print(f"Average time of generation per token: {sum(times_per_token) / len(times_per_token):.2f}s")
    print(f"First generation (avg time per token): {times_per_token[0]:.2f}s")
    avg_gen = sum(times_per_token[1:]) / (len(times_per_token) - 1)
    print(f"Average time of generation per token (excluding the first): {avg_gen:.2f}s")


if __name__ == "__main__":
    main()
