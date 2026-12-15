# nanoGPT

A compact PyTorch implementation of GPT-2 (124M) that you train from scratch on the FineWeb-Edu 10B-token sample. It follows Andrej Karpathy's "build nanoGPT" walkthrough and is meant for learning and experimentation.

## What it does

- GPT-2 style decoder-only Transformer (12 layers, 12 heads, 768 dims, 1024 context)
- Tokenizes and shards the FineWeb-Edu `sample-10BT` dataset with `tiktoken` (GPT-2 BPE)
- Trains with gradient accumulation, bfloat16 autocast, cosine learning-rate decay with warmup, and AdamW with weight decay
- Evaluates validation loss and HellaSwag accuracy every 250 steps, and prints sample generations
- Saves a log file and periodic checkpoints
- Runs on CPU, CUDA, or Apple Silicon (MPS). Multi-GPU (DDP) is supported on Linux with CUDA.

## Project structure

```text
nanoGPT/
├── .python-version
├── pyproject.toml          # project metadata and dependencies (managed with uv)
├── uv.lock
├── README.md
└── src/
    └── nanogpt/
        ├── __init__.py
        ├── fineweb.py      # downloads + tokenizes FineWeb-Edu into .npy shards
        ├── hellaswag.py    # HellaSwag download, rendering and eval helpers
        ├── train_gpt2.py   # model, data loader, and training loop
        ├── play.ipynb      # exploration notebook + training-log plots
        └── input.txt       # tiny Shakespeare text used by the notebook
```

Files created while running:

```text
src/nanogpt/edu_fineweb10B/   # token shards from fineweb.py (~20 GB)
src/nanogpt/hellaswag/        # cached HellaSwag data (downloaded on first eval)
src/nanogpt/log/              # log.txt and model_XXXXX.pt checkpoints
```

## Requirements

- Python 3.13 or newer (see `.python-version`)
- [uv](https://docs.astral.sh/uv/) for environments and dependencies
- A CUDA GPU is strongly recommended for real training
- Roughly 20 GB of free disk space for the dataset shards, plus the dataset download itself

Dependencies (in `pyproject.toml`): `datasets`, `numpy`, `requests`, `tiktoken`, `torch`, `tqdm`, `transformers`.

> **Windows and GPU note:** on Windows, the default PyPI `torch` wheel is CPU-only. If you want your NVIDIA GPU, point uv at a CUDA build of PyTorch (pick the CUDA version that matches your driver, see https://pytorch.org/get-started/locally/):
>
> ```toml
> [[tool.uv.index]]
> name = "pytorch-cu128"
> url = "https://download.pytorch.org/whl/cu128"
> explicit = true
>
> [tool.uv.sources]
> torch = { index = "pytorch-cu128" }
> ```
>
> Then verify it with `uv run python -c "import torch; print(torch.cuda.is_available())"`.

## Setup

From the project root (the folder containing `pyproject.toml`):

```bash
uv sync
```

This creates `.venv` and installs everything from `uv.lock`.

## Run order

Run every command from the project root, using `-m nanogpt.<module>` so the package-relative imports work. Do not run the files by path (`python src/nanogpt/train_gpt2.py` fails with a relative-import error).

### 1. Prepare the dataset (once)

```bash
uv run python -m nanogpt.fineweb
```

Downloads FineWeb-Edu `sample-10BT`, tokenizes it with multiple processes, and writes 100M-token shards as `edufineweb_val_000000.npy` (shard 0 is the validation set) and `edufineweb_train_000001.npy` onward. This is a large download and takes a long time.

To smoke-test the pipeline first, let it write two or three shards and stop it with `Ctrl+C`. That is enough for one validation shard and at least one training shard.

### 2. Train

```bash
uv run python -m nanogpt.train_gpt2
```

The first step also downloads the HellaSwag validation set (needs internet) into `src/nanogpt/hellaswag/`.

If you hit a CUDA out-of-memory error, lower the micro batch size. The default of 64 is sized for an 80 GB GPU:

```bash
# Linux / macOS
MICRO_BATCH=16 uv run python -m nanogpt.train_gpt2
```

```powershell
# Windows PowerShell
$env:MICRO_BATCH = 16
uv run python -m nanogpt.train_gpt2
```

The effective batch size stays at 524,288 tokens because gradient accumulation adjusts automatically. `MICRO_BATCH` must divide evenly into it (powers of two such as 4, 8, 16, 32 work).

**Multi-GPU (Linux with CUDA only):**

```bash
uv run torchrun --standalone --nproc_per_node=8 -m nanogpt.train_gpt2
```

### 3. Inspect results

Open `src/nanogpt/play.ipynb` in VS Code or Jupyter. The last cell plots train/val loss and HellaSwag accuracy from the training log. Set its log path to `log/log.txt` (relative to the notebook's folder), since that is where training writes it.

The notebook also needs plotting packages:

```bash
uv add --dev matplotlib ipykernel
```

### Optional: `HellaSwag` baseline for the pretrained GPT-2

```bash
uv run python -m nanogpt.hellaswag -m gpt2 -d cuda
```

## Training outputs

| Output | Location | Contents |
| --- | --- | --- |
| Log | `src/nanogpt/log/log.txt` | Lines like `step train loss`, `step val loss`, `step hella accuracy` |
| Checkpoints | `src/nanogpt/log/model_05000.pt`, ... | Model weights, config, step, validation loss, saved every 5,000 steps and at the end |
| Console | terminal | Per-step loss, learning rate, gradient norm, time and tokens/sec; samples every 250 steps |

To load a checkpoint:

```python
import torch
from nanogpt.train_gpt2 import GPT

ckpt = torch.load("src/nanogpt/log/model_19072.pt", weights_only=False)
model = GPT(ckpt["config"])
model.load_state_dict(ckpt["model"])
model.eval()
```

(`weights_only=False` is needed because the checkpoint stores the `GPTConfig` object.)

## Key settings

These live in `main()` in `src/nanogpt/train_gpt2.py`:

| Setting | Default | Meaning |
| --- | --- | --- |
| `total_batch_size` | 524288 | Tokens per optimizer step (about 0.5M) |
| `B` / `MICRO_BATCH` | 64 | Sequences per forward/backward pass |
| `T` | 1024 | Sequence length |
| `max_lr` / `min_lr` | 6e-4 / 6e-5 | Cosine schedule peak and floor |
| `warmup_steps` | 715 | Linear learning-rate warmup |
| `max_steps` | 19073 | About one epoch of 10B tokens |
| `use_compile` | `False` | `torch.compile` conflicts with the HellaSwag eval and generation |


## Acknowledgements

Based on Andrej Karpathy's nanoGPT / "Let's reproduce GPT-2" walkthrough. Data from [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (Hugging Face) and [HellaSwag](https://github.com/rowanz/hellaswag).