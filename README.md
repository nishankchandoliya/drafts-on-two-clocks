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

Check the oracle and the baseline engine on the public prompts (T4):

```bash
python reference/check_public.py
```

`notebooks/gpu_runner.ipynb` runs these steps on Colab or Kaggle. CPU tests:

```bash
python -m pytest -q tests
```

## Files

- `public-workloads.json`, `adapter-canary.json`, `benchmark/`: copied unchanged from the organisers participant kit
- `bench/env_check.py`: saves GPU, CPU and library versions, tokenizes the public traces and loads the pinned target
- `reference/oracle.py`: the correctness reference. Each request runs alone through the normal Transformers forward with 128-token prefill chunks and greedy argmax (lowest id wins a tie, EOS does not stop a request)
- `reference/baseline.py`: the reference engine from the brief. FIFO admission up to 8, one decode per decoding request in admission order, then one 128-token chunk for the oldest request still in prefill, one request per forward
- `reference/check_public.py`: runs the oracle and the baseline on all public prompts on a T4 and compares them token by token
- `notebooks/gpu_runner.ipynb`: runs the repo commands on a Colab or Kaggle T4
- `results/env/`: saved environment records
- `tests/`: CPU tests with a tiny random Qwen2 and fake models (includes the kit's adapter canary)
