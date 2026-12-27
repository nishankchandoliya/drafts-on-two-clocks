# Drafts on Two Clocks

An inference engine for Qwen2.5-1.5B (fp16) on one T4 GPU. It serves up to eight requests at once and tries to keep two delays low: the wait for the first token of a new request and the pause between tokens of a stream that is already running. Every emitted token has to match the target model's greedy output exactly

## How it works

- Every forward has the oracle's shape: a decode is one token of one request and a prefill chunk is up to 128 tokens of one request, at the same positions the oracle uses. The audit (`audit/`) showed that batched decode rows, a chunk and decodes in one matrix multiply, other chunk sizes and multi-token verify all change bits, so the engine does none of them
- Speed comes only from things that keep the bits: CUDA graphs for the decode (58 graphs, the KV append and attention run eagerly in between), the order of the forwards and a prefix cache that copies full 128-token blocks instead of computing them again
- The order follows two clocks. Before every forward the scheduler looks at each running stream: a chunk for a new request runs only if every stream still gets its next token within G of its last one (G = 210 ms), else the stream that waited longest decodes. When nobody would be late the oldest request still in prefill goes first. When all 8 slots are full and requests wait for one, the request closest to its end decodes, so its slot frees early
- The prefix cache keys a block by the key of the block before it plus its own 128 token ids, so a hit compares every token up to that point. A prompt made only of stored blocks gets its first token from the stored logits row when it is admitted, without a forward. A partial last chunk is always computed by its own request

## Quick start

The judge calls `make_engine(context, variant)` from `submission.py` with `optimized` (scheduler and prefix cache) or `ablation` (same graph executor, the reference engine's order, no prefix cache). The practice command runs the baseline and both variants for 3 rounds on both public traces on a T4, checks every token against the oracle, validates the schema and writes `results/practice.json`:

```bash
python bench/run_practice.py
```

## Results

Measured on a free Colab T4 (2 CPUs) with `python bench/run_practice.py`: median of 3 rounds in a rotating order, min and max in brackets. Every token of every variant is equal to the oracle (`results/practice.json`, the same run is kept unchanged in `results/v1/`):

| | Burst p95 TTFT | Pressure p95 worst gap |
| --- | --- | --- |
| baseline | 9379.2 ms [8793.4, 9672.2] | 465.5 ms [456.2, 489.8] |
| optimized | 4060.2 ms [4039.0, 4814.9] (2.31x) | 206.0 ms [200.5, 206.3] (2.26x) |
| ablation | 4910.7 ms [4774.4, 4975.8] (1.91x) | 216.7 ms [190.8, 243.1] (2.15x) |

The optimized makespan is 50% of the baseline's on Burst and 56% on Pressure and its Pressure p95 TTFT is 54%, so both guards (at most 125%) pass easily. Peak memory goes from 3088 to 3170 MiB on Burst and from 3102 to 3276 MiB on Pressure because of the stored prefix blocks. Colab is the reported platform: same GPU as Kaggle but a slower CPU, so the eager baseline is slower there. An earlier Colab session gave 9143.5 ms and 459.0 ms for the baseline (`results/runs/baseline_colab.json`)

What each part gives, from one round with the two dev settings on a Kaggle T4 (4 CPUs, `results/runs/switches_kaggle.json`, all exact):

| | Burst p95 TTFT | Pressure p95 worst gap | Pressure p95 TTFT |
| --- | --- | --- | --- |
| optimized: scheduler and prefix cache | 3997.1 ms | 204.4 ms | 6340.8 ms |
| `no-prefix`: scheduler only | 4810.5 ms | 206.2 ms | 6537.4 ms |
| `no-sched`: prefix cache only | 4137.5 ms | 192.7 ms | 7147.1 ms |
| ablation: neither | 4858.0 ms | 193.4 ms | 7400.5 ms |

- Most of the Burst gain comes from the prefix cache. The four Burst prompts that repeat or extend earlier prompts are full hits: they get their first token when they are admitted and the trace needs 22 prefill chunks instead of 30
- The scheduler cuts the Pressure TTFT but lets every gap grow close to G, so on this trace the reference order gives a slightly lower worst gap. Our gap stays near G on both machines while the baseline gap depends on the CPU. On Kaggle, where the baseline gap is 327.9 ms (`results/runs/ablation_kaggle.json`), the Pressure ratio is only 1.60x. A lower G is definately the next thing to measure
- The slowest optimized Burst round on Colab (4814.9 ms) had two short stalls where 3 or 4 decodes in a row took 33 to 94 ms instead of about 20 ms. the scheduler takes the slowest of the last 8 forwards as its cost guess, so after a stall it held new requests back for a while. None of the 4088 decodes in the two Kaggle runs took over 30 ms
- 20 synthetic traces with shared prefixes, near matches, identical prompts and outputs of 1 to 64 tokens are exact for both variants (`results/synthetic/check_kaggle.json`)
- The graph decode is bit equal to `model(...)` over 2030 decode steps and takes 18.8 ms per step against 36.0 ms (p50 wall, `results/graph_bitwise_kaggle.json`)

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

Time the baseline on both public traces with the practice driver (T4). It runs 3 rounds, checks every token against the oracle and writes the results in the format from the brief plus a `_meta.json` file with GPU clocks and step times:

```bash
python bench/run_practice.py --variants baseline --out results/runs/baseline_kaggle.json
```

Check a results file again later (the meta file also holds the oracle tokens):

```bash
python bench/validate.py results/runs/baseline_kaggle.json --variants baseline --oracle results/runs/baseline_kaggle_meta.json
```

Numerics audit on a T4 GPU. Every check compares raw bits, not tolerances:

```bash
python audit/run_audit.py
```

| Test | What is compared |
| --- | --- |
| T1 | the oracle run twice in one process and again in a new process |
| T2 | first-token logits with lm_head on all rows of the last chunk vs on the last row only |
| T3 | forward with and without an explicit attention mask, position ids and cache positions (plus, as info, the math SDPA kernel and fp16 reduced precision reduction off) |
| T4 | CUDA graph replay vs eager for the two fixed-shape parts of every layer, on real decode activations |
| T5 | attention over the cat-grown cache vs over a view of a preallocated buffer |
| T6 | decode rows computed in a batch of 2 to 8 vs one at a time, per Linear and RMSNorm and for the whole step |
| T7 | one 128-token chunk and up to 8 decode rows in the same matrix multiply vs separate calls, per op and for the whole step |
| T8 | prefill with 16, 32, 64, 256, 512 or 768-token chunks vs 128: first-token logits, KV cache and the next 8 decode rows, plus the time per chunk size |
| T9 | one forward over k + 1 known tokens (k = 1 to 7) vs k + 1 single decodes |
| T10 | top1 minus top2 logit margin at every row of the oracle that picks a token |

Single tests can run on their own and are added to the same file, for example `python audit/run_audit.py --tests T6,T7,T8,T9,T10`. T6 and T7 also run their hand written step on one request alone first and it has to match the model bit for bit, else the test is marked as not usable

Figures and the flip risk table come from the audit file (no GPU needed):

```bash
python audit/plots.py results/audit_kaggle.json
```

For each way of computing things that changes bits it takes the largest logits drift d and counts the oracle rows whose top1 - top2 margin is at most 2d. That share is the chance p that a row could flip and `(1 - p) ** rows` estimates the chance that a whole public trace stays exact

Cost table on a T4. It times every kind of forward the engine runs (decode by KV length, prefill chunks by size and past length, argmax, prompt copy, driver overhead) and keeps three numbers per point: CPU side time, wall time and GPU time with the launch gaps hidden:

```bash
python bench/profile_costs.py
```

Simulator (CPU). it runs the practice driver and the baseline engine unchanged on a simulated clock where each forward costs what the cost table says and compares the result with a measured run:

```bash
python sim/sim.py --costs results/costs/kaggle_costs.json --measured results/runs/baseline_kaggle.json
```

Real steps are not all as fast as the median and on Colab's 2 vCPUs some steps take 1.2 to 2 times longer. So when the `_meta.json` file of the measured run is there, the simulator also runs with step noise: every real step's measured time divided by its simulated time gives a ratio and each simulated step draws one ratio. The ratios of Burst drive Pressure and the other way round, so the check never uses a trace's own noise to predict itself

Lean decode bitwise test on a T4. `engine/lean.py` is our own decode forward: it calls the same modules and helper functions as the Qwen2 forward in the same order, with each layer split into part A (norm, q/k/v, rotary) and part B (o_proj, residual, norm, MLP, residual) and the attention call in between. The test runs 2,030 decode steps accross the public and synthetic prompts through both `model(...)` and the lean forward and passes only if every logits row and both KV caches have the same bits:

```bash
python audit/lean_bitwise.py
```

Graph decode on a T4. `engine/executor.py` replays the lean forward as CUDA graphs: one graph per layer for part A and one for part B, plus one for the embedding and one for the final norm and lm_head. The KV append and attention run eagerly between the two parts because their shape grows every step. The same bitwise test checks it against `model(...)` and if a row differs, it redoes that step eagerly and names the first graph part whose output is not the same:

```bash
python audit/lean_bitwise.py --graphs
```

The cost table gets the wall time of the three decode paths (`model(...)`, lean and graph) and a profile of one graph decode, without measuring the rest again:

```bash
python bench/profile_costs.py --only-paths
```

The engine (`engine/core.py`) takes the arrivals, admits them FIFO into 8 slots, asks a policy for the next forward of one request and emits a token as soon as a forward gives one. With the reference engine's order on top of the graph executor it is the `ablation` variant of `submission.py`. Timed next to the baseline it also writes one JSON line per forward to `<out>_traces.jsonl`, wich the timeline plots will use:

```bash
python bench/run_practice.py --variants baseline,ablation --out results/runs/ablation_kaggle.json
```

The two-clock scheduler needs G. `sim/sweep.py` runs our engine on the simulated clock for every G of a grid and for the baseline order, with and without the prefix cache, 15 times per point with the forward noise measured in the ablation traces. it picks the G whose lower worst-seed ratio of the two traces is highest (CPU):

```bash
python sim/sweep.py
python sim/sweep.py --costs results/costs/colab_costs.json --decode-from results/costs/kaggle_costs.json --baseline results/runs/baseline_colab.json
```

Each part can be switched off on its own for checks: `no-prefix` is the scheduler without the prefix cache and `no-sched` the prefix cache with the reference order:

```bash
python bench/run_practice.py --variants optimized,no-prefix,no-sched,ablation --rounds 1 --out results/runs/switches_kaggle.json
```

20 synthetic traces inside the envelope of the brief (chunk edges, shared prefixes, near matches, outputs 1 to 64), both variants through the practice driver and every token against the oracle (T4):

```bash
python bench/synthetic.py
```

`notebooks/gpu_runner.ipynb` runs these steps on Colab or Kaggle. CPU tests:

```bash
python -m pytest -q tests
```

## Files

- `public-workloads.json`, `adapter-canary.json`, `benchmark/`: copied unchanged from the organisers participant kit
- `bench/env_check.py`: saves GPU, CPU and library versions, tokenizes the public traces and loads the pinned target
- `bench/driver.py`: the practice driver. It releases each request at its scheduled time (on Pressure the long prompts wait for the trigger), timestamps every commit inside `emit` and checks the rules on every run: at most 8 commits per request per step, no emit before delivery, exact token counts, at most 8 active requests and the 90 s limit
- `bench/metrics.py`: nearest-rank p95, time to first token, worst gap of the steady streams and makespan
- `bench/run_practice.py`: the practice command. Loads the model once, runs the variants in a rotating order for 3 rounds with a warmup before every timed replay, reads GPU clocks before and after each replay and then checks every token against the oracle
- `bench/validate.py`: checks a results file: schema, token counts, commit and arrival times, oracle tokens
- `reference/oracle.py`: the correctness reference. Each request runs alone through the normal Transformers forward with 128-token prefill chunks and greedy argmax (lowest id wins a tie, EOS does not stop a request)
- `reference/baseline.py`: the reference engine from the brief. FIFO admission up to 8, one decode per decoding request in admission order, then one 128-token chunk for the oldest request still in prefill, one request per forward
- `reference/check_public.py`: runs the oracle and the baseline on all public prompts on a T4 and compares them token by token
- `notebooks/gpu_runner.ipynb`: runs the repo commands on a Colab or Kaggle T4
- `audit/`: the numerics audit. `common.py` holds the prompts and the bit compare, `t1_determinism.py` to `t10_margins.py` are the tests, `run_audit.py` runs them with one model load and `plots.py` makes the figures and the flip risk table
- `bench/profile_costs.py`: the cost table, measured on a T4
- `engine/costs.py`: reads the cost table, as straight lines between the measured points or as simple fitted formulas
- `sim/sim.py`: the simulator. A fake model moves a simulated clock by the cost of each forward, the real driver and engine code run on top of it
- `engine/lean.py`: the lean decode forward (part A, attention and part B for every layer) and the cos/sin table made by the model's own rotary module
- `audit/lean_bitwise.py`: the lean decode against `model(...)` bit for bit, plus the time per step of both. With `--graphs` it tests the graph executor the same way
- `engine/executor.py`: runs one forward for one request in the oracle's shape. Prefill chunks go through the normal model forward and decodes through the CUDA graphs (`EagerExecutor` uses plain `model(...)` calls for both)
- `engine/kvcache.py`: every request's own KV in the oracle's layout, why there is no paging and the exact prefix cache (`PrefixCache`)
- `engine/policy.py`: picks the next forward. `BaselineOrderPolicy` hands out the reference engine's order one forward at a time and `TwoClockPolicy` is the two-clock scheduler
- `engine/trace.py`: the trace log. One row per forward, admissions, releases, counters and the worst gap of every stream with the longest forward inside it
- `engine/core.py`: the engine: queue, admission, prefix reuse, one forward per step, commit and slot release
- `submission.py`: `make_engine(context, variant)` for the judge, plus `build()` with one switch per part
- `sim/sweep.py`: the G sweep on the simulated clock
- `bench/synthetic.py`: quick synthetic traces and the token check against the oracle
- `results/env/`: saved environment records
- `results/oracle/`: oracle and baseline check on the public prompts
- `results/runs/`: timed runs (raw results, meta files and engine traces)
- `results/practice.json`: the latest full practice run, with its `_meta.json` and `_traces.jsonl`. `results/v1/` keeps the first one unchanged
- `results/synthetic/`: the synthetic trace check
- `results/sim/`: simulator checks and the G sweep
- `tests/`: CPU tests with a tiny random Qwen2 and fake models (includes the kit's adapter canary)
