# nanoGPT

A compact PyTorch implementation of a GPT-style autoregressive language model. This project is designed for learning and experimentation: you can train a character-level or token-level model on your own text data, run text generation, and modify model and training configurations without a large framework or complex setup.

## Features

- GPT-style decoder-only Transformer
- Character-level and token-level training support
- Configurable model size, context length, and training settings
- CPU, CUDA, and Apple Silicon/MPS device support
- Checkpoint saving and text generation
- Small, readable codebase suitable for learning

## Project structure

```text
nanoGPT/
├── README.md
├── config/           # Training and model configuration files
├── data/             # Dataset preparation scripts and datasets
├── model.py          # GPT model implementation
├── train.py          # Training script
└── sample.py         # Text generation script
```

> Directory names may vary depending on the current project layout. Run `ls` (Linux/macOS) or `dir` (Windows) to confirm the files available in your checkout.

## Requirements

- Python 3.10 or newer
- PyTorch 2.0 or newer
- NumPy
- Optional: CUDA GPU, for faster training

Verify your Python and PyTorch installations:

```bash
python --version
python -c "import torch; print(torch.__version__)"
```

## Setup

### 1. Clone the repository

```bash
git clone <repository-url>
cd nanoGPT
```

If you already downloaded the project, open a terminal in the project directory:

```bash
cd c:\Users\bhanu\Documents\AI_Engineering\Python\Projects\nanoGPT
```

### 2. Create a virtual environment

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**Linux or macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

Install PyTorch using the instructions for your system from https://pytorch.org/get-started/locally/. Then install the remaining packages:

```bash
python -m pip install --upgrade pip
python -m pip install numpy
```

If the project provides a requirements file, install it with:

```bash
python -m pip install -r requirements.txt
```

## Prepare a dataset

For a small character-level experiment, prepare a text file and create a dataset directory:

```text
data/my_dataset/
└── input.txt
```

A common workflow is to add `prepare.py` inside the dataset directory, then run:

```bash
python data/my_dataset/prepare.py
```

This should create training artifacts such as `train.bin` and `val.bin`. The exact filenames and preparation command depend on the scripts included in the project.

As a first run, you can usually use a Shakespeare dataset by following the project's data preparation command, for example:

```bash
python data/shakespeare_char/prepare.py
```

## Train the model

Start training with the default or a dataset-specific configuration:

```bash
python train.py
```

A common command with explicit settings is:

```bash
python train.py --dataset=shakespeare_char --batch_size=64 --block_size=256 --max_iters=5000
```

Important settings to consider:

- `--dataset`: Dataset directory under `data/`
- `--batch_size`: Number of sequences per training step
- `--block_size`: Maximum sequence length seen by the model
- `--n_layer`: Number of Transformer blocks
- `--n_head`: Number of attention heads
- `--n_embd`: Embedding and hidden dimension
- `--learning_rate`: Optimizer learning rate
- `--max_iters`: Total number of training iterations
- `--eval_interval`: How often to evaluate validation loss
- `--out_dir`: Directory for saved checkpoints

Example for a smaller machine:

```bash
python train.py --batch_size=16 --block_size=128 --n_layer=4 --n_head=4 --n_embd=256 --device=cpu
```

Training checkpoints are usually saved in an output directory such as `out/`. Training can be stopped with `Ctrl+C`; saved checkpoints can be used for later sampling or resumed training.

## Generate text

After training, generate text from the latest checkpoint:

```bash
python sample.py --out_dir=out
```

Useful generation arguments include:

- `--out_dir`: Checkpoint directory
- `--start`: Initial prompt, or `FILE:path.txt` for a prompt from a file
- `--num_samples`: Number of texts to generate
- `--max_new_tokens`: Number of tokens to generate
- `--temperature`: Controls randomness; lower values are more deterministic
- `--top_k`: Limits sampling to the `k` most likely next tokens

Example:

```bash
python sample.py --out_dir=out --start="To be" --num_samples=3 --max_new_tokens=500 --temperature=0.8 --top_k=200
```

## Configuration

Configuration can usually be provided through:

1. Command-line arguments
2. Python configuration files in `config/`
3. A configuration file loaded by `train.py`

For example:

```bash
python train.py config/train_my_dataset.py
```

Keep training and sampling settings consistent, especially the vocabulary size, block size, model dimensions, and checkpoint directory.

## Troubleshooting

### Out-of-memory error

Reduce `batch_size`, `block_size`, model size (`n_layer`, `n_head`, `n_embd`), or use CPU offloading where supported. Add gradient accumulation if it is available in the implementation.

### Slow CPU training

Use a CUDA-enabled GPU if available, a smaller model, or a smaller dataset. CPU training is primarily useful for debugging and small experiments.

### No module named `torch`

Activate the virtual environment and install PyTorch for your operating system:

```bash
python -m pip install torch
```

For GPU acceleration, follow the CUDA-specific installation instructions from PyTorch rather than using a generic CPU build.

### Checkpoint not found

Confirm the checkpoint path and ensure training has completed an evaluation or saving interval. Pass the correct directory to `--out_dir` in `sample.py`.

## Reproducibility

For repeatable experiments:

- Keep a copy of the training configuration
- Record the random seed
- Track dataset changes
- Save model checkpoints and generated samples
- Pin Python and package versions

A dependencies lock can be created with:

```bash
python -m pip freeze > requirements.txt
```

## License

Add the license for this project here if you have not already included one.

## Acknowledgements

This project is inspired by the small GPT implementations used to teach modern Transformer language models. PyTorch and the open research community make these experiments accessible on local machines.
