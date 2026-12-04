<p>
  <img src="docs/source/imgs/accelerate_logo.png" alt="Accelerate" width="360" />
</p>

# accelerate-nano

[![nanolized by nanolize](https://img.shields.io/badge/nanolized_by-nanolize-76B900?style=flat&labelColor=050607)](https://nvlabs.github.io/nanolize/)
[![Upstream](https://img.shields.io/badge/upstream-huggingface%2Faccelerate%40bcc1fe6c-050607?style=flat&labelColor=16181B)](https://github.com/huggingface/accelerate/tree/bcc1fe6c8a53945effd3987caf6ee2069148ae84)
[![Source Tokens](https://img.shields.io/badge/source_tokens-%E2%88%9242.5%25-76B900?style=flat&labelColor=050607)](#2-size--scope-breakdown)
[![Behavior Checks](https://img.shields.io/badge/behavior_checks-153%2F153_pass-76B900?style=flat&labelColor=050607)](#3-verification--benchmarks)
[![License](https://img.shields.io/badge/license-Apache--2.0-4C7614?style=flat&labelColor=050607)](LICENSE)
[![Verification Demo](https://img.shields.io/badge/demo-verification_report-76B900?style=flat&labelColor=050607)](https://nvlabs.github.io/nanolize/results/accelerate/)

A [*nanolize*](https://nvlabs.github.io/nanolize/) rewrite of [`huggingface/accelerate`](https://github.com/huggingface/accelerate/tree/bcc1fe6c8a53945effd3987caf6ee2069148ae84) at commit `bcc1fe6c` — **42.5% fewer source tokens** (`382,004 → 219,543`; **−43.6%** with the rewritten configuration files, **−39.0%** across the whole repository), keeping all **49 / 49 capabilities** and passing all **153 / 153 frozen behavior checks** and **7 / 7 installation checks** (CPU-only run `acccpu1`).

> The original upstream README is preserved in [`README.md`](README.md). To inspect the exact rewrite diff against the upstream snapshot, run `git diff 51a8967f 47503255` (the upstream snapshot and the rewrite, the first two commits of this repository).

---

## 1. Nanolization Summary

| Field | Value |
|---|---|
| **Upstream Repository** | [`huggingface/accelerate`](https://github.com/huggingface/accelerate) |
| **Base Commit** | [`bcc1fe6c8a53945effd3987caf6ee2069148ae84`](https://github.com/huggingface/accelerate/tree/bcc1fe6c8a53945effd3987caf6ee2069148ae84) (`bcc1fe6c`) |
| **License** | Apache License 2.0 ([`LICENSE`](LICENSE)) |
| **Domain / Language** | PyTorch distributed training & big-model inference · Python |
| **Scope** | `all` — **49 / 49** capabilities retained (`0` dropped) |
| **Source-Only Size** | `382,004 → 219,543` tokens (**−42.5%**, 57.47% retained) |
| **Rewritten Code Size** | `397,519 → 224,069` tokens (**−43.6%**, 56.37% retained) · `46,985 → 29,152` lines (**−38.0%**) |
| **Kept Verbatim** | `28` files · `47,185` tokens (byte-identical to upstream) |
| **Whole Repository Size** | `444,704 → 271,254` tokens (**−39.0%**, 61.00% retained; source & config, excluding tests) |
| **Behavior Checks** | **153 / 153 passed** (`11` original retained + `142` contract checks; `143` designed/recovered test files included under `tests/`) |
| **Installation Checks** | **7 / 7 passed** (build, install, import, CLI entrypoints) |
| **Performance Criteria** | Not measured (`performance_not_measured` — all 4 GPU claims skipped on CPU-only run) |
| **Run Status** | `completed_with_gaps` (see [Section 4](#4-verification-scope--known-gaps)) |
| **Run Cost & Wall Time** | `$274.04` · `2h 23min` |
| **Harness & Agent** | *nanolize* (`main@2841a15f`) · Claude Fable 5.2 (`effort=high`, `scope=all`, `performance=on`, CPU-only `acccpu1`) · `2026-12-02` |
| **Interactive Demo** | [nvlabs.github.io/nanolize/results/accelerate/](https://nvlabs.github.io/nanolize/results/accelerate/) |

---

## 2. Size & Scope Breakdown

Measured across source and configuration files (excluding tests; tiktoken `cl100k_base`):

| Category | Lines (Orig → Nano) | Tokens (Orig → Nano) | Token Change |
|---|---:|---:|---:|
| **Rewritten code** (source `382,004 → 219,543`, config `15,515 → 4,526`) | 46,985 → 29,152 | 397,519 → 224,069 | **−43.6%** |
| **Kept verbatim** (28 files, unchanged bytes) | — | 47,185 → 47,185 | 0.0% |
| **Total (source & config, excl. tests)** | — | 444,704 → 271,254 | **−39.0%** |

- Core library files under `src/accelerate/`: `82 → 77` files.
- Code-only tokens (excluding docstrings/comments) in rewritten files: `287,584 → 207,085` (documentation share `53.7% → 13.4%`).

**What was kept verbatim (28 files, 47,185 tokens):**
- **Optional-dependency integrations** whose tests were skipped or not importable in the CPU-only environment: `bnb` (`bitsandbytes`), `fp8` (`torchao` / Transformer Engine), and `rich-traceback` (`rich`)
- **Scope-required support files**: `test-utils` (`src/accelerate/test_utils/`) and `packaging` (`setup.py`)

---

## 3. Verification & Benchmarks

### 3.1 Run Verification Summary (`acccpu1`, CPU-only)

| Verification Track | Result | Notes |
|---|---|---|
| **Frozen behavior checks** | **153 / 153 pass** | `142` contract checks + `11` original retained checks (81 designed tests & 29 scenario files with 610 cases) |
| **Installation checks** | **7 / 7 pass** | Package installs cleanly and exposes the `accelerate` CLI entrypoints |
| **Performance criteria** | **Not measured (0 / 4)** | All 4 declared benchmarks require GPUs (`big-model-inference`, `regional-compilation`, `fsdp2-memory`, `gradient-accumulation-sync`) |
| **Upstream unit test replay** | **0 regressions** | Of 396 tests left out at conversion (276 kept, 30 migrated, 90 unverified): 230 kept replayed (159 passed on both), 114 coupled replayed (59 passed on both); 5 files not replayed |
| **Run cost & wall time** | `$274.04` · `2h 23min` | End-to-end *nanolize* rewrite run |

### 3.2 Project-Page Demo Reference (GPU)

- The interactive project-page demo at [nvlabs.github.io/nanolize/results/accelerate/](https://nvlabs.github.io/nanolize/results/accelerate/) evaluates the code of this repository against base commit `bcc1fe6c` on NVIDIA H100 GPUs, after delivery: `6 / 6` byte-identical script outputs (training on one GPU, mixed precision, two GPUs, big-model dispatch, save and resume, refused inputs), `0.98×`–`1.03×` speed on six benchmarks, and the same result of the repository's own 41 test files on both trees (`477` passed, `7` failed, `172` skipped).
- This repository specifically archives the **CPU-only run (`acccpu1`)**, where GPU execution and GPU performance benchmarks were not run.

---

## 4. Verification Scope & Known Gaps

*nanolize* reports verification outcomes and boundaries explicitly rather than claiming complete equivalence:

- **Verification environment**: `Python 3.12`, `torch 2.14.1+cpu`, CPU-only nodes. Absent from the run environment: GPU/CUDA, `torchao`, `transformer-engine`, `bitsandbytes`, and `rich`.
- **Skipped baseline cases**: On the original repository in this CPU environment, 117 cases across 18 retained checks were skipped (slow tests, GPU, DeepSpeed, `torchao`, Hugging Face Hub).
- **Recorded run gaps (`completed_with_gaps`)**:
  - `behavior_obligations_incomplete`: 4 capabilities marked partial because no active case ran on the original tree in this CPU environment (`utils-core` `imports`, `cli-launch` `kept-test_deepspeed_multiple_model`, and their parent groups).
  - `original_checks_not_verified`: 90 original test functions from conversion remained unverified (0 regressions observed on replayed tests).
  - `performance_not_measured`: All 4 declared GPU performance claims had `no_gpu_available` and were not timed.
- **Advisory size target**: The 50% token-reduction target (`198,759` tokens) was advisory and was not met under full-scope (`scope=all`) retention (`56.37%` of rewritten tokens retained; `−43.6%`).

---

## 5. Quick Start

### Installation

Requires Python 3.11+ and PyTorch (verified in this run on Python 3.12 with `torch 2.14.1+cpu`).

```bash
git clone https://github.com/nanolize/accelerate-nano.git
cd accelerate-nano

# Install in editable mode
python -m pip install -e .
```

### Basic Usage

```python
import torch
from accelerate import Accelerator

accelerator = Accelerator()
model = torch.nn.Linear(8, 1)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
data = torch.utils.data.DataLoader(
    list(zip(torch.randn(64, 8), torch.randn(64, 1))),
    batch_size=16,
)

model, optimizer, data = accelerator.prepare(model, optimizer, data)
for xb, yb in data:
    optimizer.zero_grad()
    loss = (model(xb) - yb).pow(2).mean()
    accelerator.backward(loss)
    optimizer.step()
```

```bash
# CLI configuration and launch
accelerate env
accelerate config
accelerate launch examples/nlp_example.py
```

### Running Tests

```bash
# Run nanolize frozen contract tests
python -m pytest tests/nanolize_contracts

# Run unit tests
python -m pytest tests
```

---

## 6. Repository Layout & Differences from Upstream

### Layout

- `src/accelerate/` — Core library (`accelerator.py`, `big_modeling.py`, `checkpointing.py`, `data_loader.py`, `hooks.py`, `launchers.py`, `local_sgd.py`, `logging.py`, `optimizer.py`, `scheduler.py`, `state.py`, `tracking.py`, `commands/`, `utils/`, `test_utils/`)
- `examples/` — Training and inference examples (NLP, vision, DeepSpeed, FSDP, config templates)
- `benchmarks/` — Big model inference, FP8 (`torchao`, Transformer Engine), FSDP2, and `torch.compile` benchmark scripts
- `manim_animations/` & `utils/` & `docker/` — Auxiliary scripts and Dockerfiles
- `tests/` — Upstream unit tests plus 143 frozen contract and recovered behavior test files (`tests/nanolize_contracts/`, `test_nanolize_recovered_*.py`)

### Key Differences from Upstream (`bcc1fe6c`)

- **Consolidated modules**: 6 source files were merged into fewer files — notably the `src/accelerate/commands/menu/` package was consolidated into a single `src/accelerate/commands/menu.py` (`3,624` tokens). Overall, 5 internal module paths and 5 unused public symbols (`4` methods of `BulletMenu` and `is_torch_xpu_tensor`) were removed, with `0` contract names dropped.
- **Non-functional repo files trimmed**: `.devcontainer/`, `.pre-commit-config.yaml`, `CODE_OF_CONDUCT.md`, `CONTRIBUTING.md`, `SECURITY.md`, `Makefile`, most `.github/workflows/` CI files, Sphinx markdown docs/images, and per-directory READMEs were removed during nanolization.
- **Preserved documentation**: Upstream [`README.md`](README.md) is kept at the repository root with a top notice linking here, and [`LICENSE`](LICENSE) is preserved verbatim.
- **Inspecting exact changes**: Commit 1 (`51a8967f`) is the unmodified upstream snapshot at `bcc1fe6c`; Commit 2 (`47503255`) applies the nanolized rewrite and documentation. Later commits change this document only.

---

## 7. About *nanolize*, License & Citation

[*nanolize*](https://nvlabs.github.io/nanolize/) rewrites a repository from scratch into a nano one — cutting code tokens while preserving selected behaviors under frozen verification.

- **Project Page**: [nvlabs.github.io/nanolize/](https://nvlabs.github.io/nanolize/)
- **Documentation**: [ggeeyyi.github.io/nanolize-docs/](https://ggeeyyi.github.io/nanolize-docs/)
- **Organization**: [github.com/nanolize](https://github.com/nanolize)

### License & Attribution

This repository is a derivative work of [🤗 Accelerate](https://github.com/huggingface/accelerate) and remains licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)). All original copyrights belong to The HuggingFace Team.

### Citation

If you use this codebase, please cite the original **🤗 Accelerate** project (and optionally ***nanolize***):

```bibtex
@Misc{accelerate,
  title        = {Accelerate: Training and inference at scale made simple, efficient and adaptable.},
  author       = {Sylvain Gugger and Lysandre Debut and Thomas Wolf and Philipp Schmid and Zachary Mueller and Sourab Mangrulkar and Marc Sun and Benjamin Bossan},
  howpublished = {\url{https://github.com/huggingface/accelerate}},
  year         = {2022}
}

@techreport{nanolize2026,
  title  = {nanolize Code with Agents},
  author = {{nanolize Contributors}},
  year   = {2026}
}
```
