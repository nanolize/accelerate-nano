import torch
from torch.utils.benchmark import Compare, Timer
from transformers import AutoConfig, AutoModelForCausalLM

from accelerate.test_utils.testing import get_backend
from accelerate.utils import compile_regions


torch.set_float32_matmul_precision("high")

INFERENCE_STMT = "model(input_ids, use_cache=False)"
# Compile time is the first call of a model that has nothing compiled or cached
COMPILE_STMT = f"torch._dynamo.reset(); torch._inductor.utils.clear_inductor_caches(); {INFERENCE_STMT}"
# description, statement, number of runs
COMPILE = ("Compile time", COMPILE_STMT, 2)
INFERENCE = ("Inference time", INFERENCE_STMT, 100)

torch_device_type = get_backend()[0]

results = []
for model_id in [
    # Llama models that are not gated
    "NousResearch/Llama-3.2-1B",
    "NousResearch/Hermes-3-Llama-3.2-3B",
    "NousResearch/Hermes-3-Llama-3.1-8B",
    "NousResearch/Nous-Hermes-Llama2-13b",
]:
    with torch.device(torch_device_type):
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(model_id))
        model = model.to(dtype=torch.float16).eval()
    full_compilation = torch.compile(model)
    regional_compilation = compile_regions(model)

    for sub_label, timed_model, (description, stmt, number) in [
        ("Baseline", model, INFERENCE),
        ("Full compilation", full_compilation, COMPILE),
        ("Full compilation", full_compilation, INFERENCE),
        ("Regional compilation", regional_compilation, COMPILE),
        ("Regional compilation", regional_compilation, INFERENCE),
    ]:
        for batch_size, sequence_length in [(1, 128), (4, 128)]:
            input_ids = torch.randint(0, 1000, size=(batch_size, sequence_length), device=torch_device_type)
            timer = Timer(
                label=model_id,
                sub_label=sub_label,
                description=f"{description} ({batch_size}x{sequence_length})",
                globals={"model": timed_model, "input_ids": input_ids},
                stmt=stmt,
            )
            results.append(timer.timeit(number=number))

compare = Compare(results)
compare.colorize()
compare.print()
