# Drafts on Two Clocks

An inference engine for Qwen2.5-1.5B (fp16) on one T4 GPU. It serves up to eight requests at once and tries to keep two delays low: the wait for the first token of a new request and the pause between tokens of a stream that is already running. Every emitted token has to match the target model's greedy output exactly

This is a work in progress. The baseline, the engine and the measured results get added here as each part is tested

## Setup

GPU runs use one NVIDIA T4 on Colab or Kaggle with the versions pinned in the participant kit:

```bash
python benchmark/setup_t4.py
```

It removes torchaudio, installs torch 2.12.0+cu126, torchvision 0.27.0+cu126 and transformers 5.15.1 and then checks the GPU. On Kaggle choose the "GPU T4 x2" accelerator and set `CUDA_VISIBLE_DEVICES=0` so that only one T4 is visible

Tokenize the public practice traces (CPU is enough):

```bash
python benchmark/prepare_inputs.py --out public-inputs.json
```

Record the GPU runtime and check that the pinned target loads:

```bash
python bench/env_check.py
```

`notebooks/gpu_runner.ipynb` runs these steps on Colab or Kaggle. CPU tests:

```bash
python -m pytest -q tests
```

## Files

- `public-workloads.json`, `adapter-canary.json`, `benchmark/`: copied unchanged from the organisers participant kit
- `bench/env_check.py`: saves GPU, CPU and library versions, tokenizes the public traces and loads the pinned target
- `notebooks/gpu_runner.ipynb`: runs the repo commands on a Colab or Kaggle T4
- `results/env/`: saved environment records
- `tests/`: CPU tests
