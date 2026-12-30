# Drafts on Two Clocks

An inference engine for Qwen2.5-1.5B (fp16) on one T4 GPU. It serves up to eight requests at once and tries to keep two delays low: the wait for the first token of a new request and the pause between tokens of a stream that is already running. Every emitted token has to match the target model's greedy output exactly

## How it works

- Every forward has the oracle's shape: a decode is one token of one request and a prefill chunk is up to 128 tokens of one request, at the same positions the oracle uses. The audit (`audit/`) showed that batched decode rows, a chunk and decodes in one matrix multiply, other chunk sizes and multi-token verify all change bits, so the engine does none of them
- Speed comes only from things that keep the bits. The main one is CUDA graphs. A decode through `model(...)` launches more than a thousand small GPU kernels one by one and the CPU needs longer for that than the GPU for the work. As graphs the same kernels start with 58 calls and only the KV append and attention run eagerly in between
- Prefill chunks run as graphs too, also the short last chunk of a prompt: its row-wise parts compute a few extra rows that nobody reads and attention gets only the real ones. How many rows a length needs to keep its bits comes from audit test T11. Last chunks of up to 16 tokens go through `model(...)`, because there extra rows change the order of the sums in the RMSNorm. Every chain of graphs is checked against `model(...)` once when it is built and is not used if a bit differs
- The order of the forwards is the reference engine's: one decode for every running stream, then one chunk for the oldest request still in prefill
- The prefix cache keys a block by the key of the block before it plus its own 128 token ids, so a hit compares every token up to that point. A prompt made only of stored blocks gets its first token from the stored logits row when it is admitted, without a forward. A partial last chunk is always computed by its own request

## Quick start

The judge calls `make_engine(context, variant)` from `submission.py` with `optimized` (everything above) or `ablation` (the same engine without the graphs, every forward runs op by op). The practice command runs the baseline and both variants for 3 rounds on both public traces on a T4, checks every token against the oracle, validates the schema and writes `results/practice.json`:

```bash
python bench/run_practice.py
```

## Results

### The submitted engine

`python bench/run_practice.py` on a free Colab T4 (2 CPUs), commit `9de2da1`: median of 3 rounds in a rotating order, min and max in brackets. Every token of every variant is equal to the oracle (`results/practice.json`, the printed summary is `results/final_run_log.txt`, all tables are in `results/tables.md`):

| | Burst p95 TTFT | Pressure p95 worst gap |
| --- | --- | --- |
| baseline | 9325.2 ms [9250.1, 9571.9] | 459.9 ms [373.2, 463.4] |
| **`optimized`** | 3982.8 ms [3820.5, 4032.5] (2.34x) | 191.9 ms [178.5, 197.0] (2.40x) |
| `ablation`: no graphs | 7965.6 ms [7951.3, 8001.1] (1.17x) | 443.4 ms [387.6, 469.1] (1.04x) |

![Worst gap on Pressure, median round](results/figures/timeline_pressure_practice.png)

- The graphs do nearly all of it. The same engine without them is only 1.17x faster on Burst and nearly the same as the baseline on Pressure
- In the round of the figure (the median one for both) the worst gap on Pressure holds the same 8 forwards with and without the graphs, 7 decodes and one chunk. Each of them only takes about half as long
- The makespan is 49% of the baseline's on Burst and 54% on Pressure and the Pressure p95 TTFT is 52%, so both guards (at most 125%) pass easily. Peak memory goes from 3429 to 3485 MiB on Burst and from 3443 to 3592 MiB on Pressure

### One part changed at a time

`python bench/run_ablations.py --engine` in an earlier Colab session, also 3 rounds and every token right (`results/ablations/engine_colab.json`). Every line below `optimized` changes one part of it. This commit still sent short last chunks of up to 16 tokens through the graphs, but the public prompts have no such chunks, so the forwards are the same:

| | Burst p95 TTFT | Pressure p95 worst gap |
| --- | --- | --- |
| baseline | 9378.6 ms [9149.8, 9787.4] | 424.6 ms [422.8, 440.3] |
| **`optimized`** | 4163.7 ms [3984.7, 4242.3] (2.25x) | 196.3 ms [193.6, 205.8] (2.16x) |
| `ablation`: no graphs | 7643.4 ms [7599.4, 8096.8] (1.23x) | 430.9 ms [412.7, 436.2] (0.99x) |
| no prefix cache | 4868.9 ms [4595.2, 4871.0] (1.93x) | 187.1 ms [185.0, 198.7] (2.27x) |
| with the scheduler, G = 210 ms | 4256.5 ms [4078.4, 4284.0] (2.20x) | 204.6 ms [199.5, 213.2] (2.08x) |
| with the scheduler, G = 190 ms | 4135.1 ms [3995.4, 4228.9] (2.27x) | 186.4 ms [185.8, 187.7] (2.28x) |
| equal prompts share their output | 3723.2 ms [3722.1, 3805.8] (2.52x) | 189.3 ms [189.2, 191.8] (2.24x) |
| next forward launched early | 4060.4 ms [4044.4, 4065.7] (2.31x) | 187.3 ms [187.2, 192.3] (2.27x) |

- The prefix cache helps on Burst because prompts repeat there. On Pressure there is no gain
- The scheduler gives no clear gain on these two traces. It is off because of the numbers on many other traces further down
- Early launch gives 2% on Burst and 5% on Pressure. The gain on Burst is smaller than the spread between the rounds, so it is off. Sharing the output of equal prompts is the biggest step on Burst. it is off too, because then not every request runs its own forwards and the brief does not say if that is allowed
- `results/figures/timeline_pressure_early_launch.png` shows the round with the median gap of `optimized`. Both worst gaps hold 7 decodes and one chunk, but with early launch the next forward is already in the GPU's queue when one ends, so each one is a bit shorter: 187 ms and not 196 ms. In `results/figures/timeline_burst_shared_output.png` b8 and b10 copy the tokens of an earlier request with the same prompt and give their slots back early. b9 gets its first token at 2758 ms and not at 3392 ms, b11 at 4046 ms and not at 4404 ms

The 3 worst cases of the brief on a Kaggle T4 (`results/robustness/engine_worst_kaggle.json`): 24 prompts of 768 tokens with 64 outputs each, all at 0 ms, all at 5,000 ms or as 4 streams and 20 prompts. `optimized` needs 40.3 to 45.3 s and `ablation` 68.1 to 73.5 s, the limit is 90 s. All 72 requests are exact with both and the peak memory of `optimized` is 4065 MiB

### Older versions and the scheduler

The tables from here on to the simulated ones are from versions before the submitted engine. The first version had a two-clock scheduler in front of the graphs, ran prefill chunks through the model and its ablation had neither the scheduler nor the prefix cache. Those two are called `v1` and `v1-ablation` now. In result files and figures made before that they have the names `optimized` and `ablation`
The scheduler looks at every running stream before each forward: a chunk for a new request runs only if every stream still gets its next token within G of its last one (G = 210 ms), else the stream that waited longest decodes. When nobody would be late the oldest request still in prefill goes first. When all 8 slots are full and requests wait for one, the request closest to its end decodes, so its slot frees early. it is still in the code as a switch but off, the tables below show why

### First version

Measured on a free Colab T4 (2 CPUs) with `python bench/run_practice.py`: median of 3 rounds in a rotating order, min and max in brackets. Every token of every variant is equal to the oracle (`results/v1/practice.json`):

| | Burst p95 TTFT | Pressure p95 worst gap |
| --- | --- | --- |
| baseline | 9379.2 ms [8793.4, 9672.2] | 465.5 ms [456.2, 489.8] |
| v1 | 4060.2 ms [4039.0, 4814.9] (2.31x) | 206.0 ms [200.5, 206.3] (2.26x) |
| v1-ablation | 4910.7 ms [4774.4, 4975.8] (1.91x) | 216.7 ms [190.8, 243.1] (2.15x) |

The makespan of v1 is 50% of the baseline's on Burst and 56% on Pressure and its Pressure p95 TTFT is 54%, so both guards (at most 125%) pass easily. Peak memory goes from 3088 to 3170 MiB on Burst and from 3102 to 3276 MiB on Pressure because of the stored prefix blocks. Colab is the reported platform: same GPU as Kaggle but a slower CPU, so the eager baseline is slower there. An earlier Colab session gave 9143.5 ms and 459.0 ms for the baseline (`results/runs/baseline_colab.json`)

### The limit G and what each part gives

`python bench/run_ablations.py` on a free Colab T4, 3 rounds, every token of every setting is equal to the oracle (`results/ablations/public_colab.json`, all rounds and 4 more settings in there). The baseline of this session has 9132.4 ms and 424.5 ms, so the ratios are not the same as in the table above:

| | Burst p95 TTFT | Pressure p95 worst gap | Pressure p95 TTFT vs baseline |
| --- | --- | --- | --- |
| G = 170 ms | 4851.1 ms (1.88x) | 169.9 ms (2.50x) | 53% |
| G = 190 ms | 4520.6 ms (2.02x) | 183.7 ms (2.31x) | 52% |
| G = 210 ms, `v1` | 4091.7 ms (2.23x) | 204.4 ms (2.08x) | 54% |
| G = 230 ms | 3974.7 ms (2.30x) | 229.8 ms (1.85x) | 47% |
| G = 260 ms | 3858.9 ms (2.37x) | 254.8 ms (1.67x) | 39% |
| `no-sched`: reference order, prefix cache | 4187.2 ms (2.18x) | 227.0 ms (1.87x) | 55% |
| `no-prefix`: scheduler, no prefix cache | 5033.7 ms (1.81x) | 208.6 ms (2.03x) | 55% |
| `v1-ablation`: reference order, no prefix cache | 5053.0 ms (1.81x) | 202.8 ms (2.09x) | 57% |
| `no-graphs`: scheduler and prefix cache, eager decode | 9601.6 ms (0.95x) | 235.7 ms (1.80x) | 92% |

![G sweep](results/figures/g_sweep_colab.png)

- G moves time from one clock to the other. Only 190 to 210 ms keeps both at 2x
- Without the graphs the engine is not faster than the baseline on Burst, so the graphs are the base of everything else. The scheduler does not compute anything faster
- The gap of the reference order is one round: 7 decodes and one chunk. On Colab a chunk normally takes 40 ms but there are phases of a few seconds where every eager forward is slower and in all three rounds the chunk in the worst gap took 57 to 70 ms. The two shared CPUs are the likely reason because the GPU work of a chunk is only 26 to 28 ms
- Most of the Burst gain comes from the prefix cache. The four Burst prompts that repeat or extend earlier prompts are full hits: they get their first token when they are admitted and the trace needs 22 prefill chunks instead of 30
- Our gap stays near G on every machine while the baseline gap depends on the CPU. On a Kaggle T4 with 4 CPUs the baseline gap is 327.9 ms (`results/runs/ablation_kaggle.json`) and the Pressure ratio of v1 is only 1.60x
- The slowest v1 round of Burst on Colab (4814.9 ms) shows a weak point of the scheduler. It guesses the cost of a chunk from the slowest of the last 8 chunks. In that round one chunk took 69 ms while the median chunk took 45 ms. with 7 running streams the guess said that the last stream would wait just over G = 210 ms, so the next chunk was held back. As long as no chunk runs no new time comes in, so the guess stayed at 69 ms and request b7 waited from 1.6 s to 4.5 s for its first chunk (`results/figures/timeline_burst_v1.png`). In the other two rounds it started at 1.3 s
- On Pressure the worst gap of v1 holds two prefill chunks and 6 decodes, the one of the reference order one chunk and 7 decodes (`results/figures/timeline_pressure_v1.png`). G = 210 ms leaves room for the second chunk, that is why its gap is often the larger one
- 20 synthetic traces with shared prefixes, near matches, identical prompts and outputs of 1 to 64 tokens are exact for v1 and v1-ablation (`results/synthetic/check_kaggle.json`)
- The graph decode is bit equal to `model(...)` over 2030 decode steps and takes 18.8 ms per step against 36.0 ms (p50 wall, `results/graph_bitwise_kaggle.json`)

### Prefill chunks as graphs

`python audit/lean_bitwise.py --chunks` runs every chunk of the test prompts through the graphs and through `model(...)`. On a Colab T4 288 full chunks (36,864 logits rows), 46 short ones, the 445 rows after them and 4,984 KV tensors have the same bits both ways (`results/chunk_bitwise_colab.json`, on a Kaggle T4 too: `results/chunk_bitwise_kaggle.json`). A full chunk takes 30 to 34 ms as graphs and 38 to 46 ms through `model(...)`, a short one 25 to 31 ms and 39 to 54 ms (p50 wall per number of tokens before it or per graph size)

The numbers of this table are from an earlier commit that had graphs only for the full chunks. `python bench/run_ablations.py --chunks` runs both public traces with this switch on, 3 rounds, every token is equal to the oracle (`results/ablations/chunks_colab.json`):

| | Burst p95 TTFT | Pressure p95 worst gap |
| --- | --- | --- |
| baseline | 10204.4 ms | 509.5 ms |
| G = 210 ms, `v1` | 4137.5 ms (2.47x) | 213.2 ms (2.39x) |
| `no-sched` | 4307.8 ms (2.37x) | 203.5 ms (2.50x) |
| `no-sched+chunks` | 4096.8 ms (2.49x) | 199.2 ms (2.56x) |
| G = 170 ms with chunk graphs | 5033.3 ms (2.03x) | 211.5 ms (2.41x) |
| G = 190 ms with chunk graphs | 5164.2 ms (1.98x) | 218.6 ms (2.33x) |
| G = 210 ms with chunk graphs | 3785.2 ms (2.70x) | 267.1 ms (1.91x) |
| G = 230 ms with chunk graphs | 4016.6 ms (2.54x) | 260.3 ms (1.96x) |
| G = 260 ms with chunk graphs | 3623.6 ms (2.82x) | 306.8 ms (1.66x) |

![G sweep with chunk graphs](results/figures/g_sweep_colab_chunks.png)

- The reference order with the prefix cache and the chunk graphs is the only setting with chunk graphs that has both clocks near 2.5x
- The scheduler does not keep its limit any more. A chunk in the middle of a prompt gives no token, so nobody waits for the GPU after it. As graphs it is queued after about 10 ms while the GPU needs about 28 ms for it. The scheduler reads its costs from the trace and sees only the 10 ms, so it starts 3 or 4 chunks in a row and the next decode has to wait untill all of them are done (up to 90 ms). With the eager forward this did not show because there the CPU is the slow side

The short last chunk of a prompt was still eager in that run. A graph has a fixed number of rows, so a chunk of 60 tokens has to run in one with 64 rows. Its row-wise parts then compute 4 extra rows that nobody reads and attention gets only the real ones. Audit test T11 looks for the sizes that keep the bits. Not every size does: a chunk of 80 tokens keeps them with 100 rows but not with 128, because the matrix product of `k_proj` gives other bits there. That gives 10 graph sizes for 17 to 127 tokens

1 to 16 tokens still go through the model, because the mean inside the RMSNorm adds its numbers in another order when a chunk has fewer than 16 rows. fp16 rounding hides that most of the time, a first version with smaller graphs passed the bit test and only the bigger T11 found 15 chunks with other bits. T11 for the submitted engine, with 20 pieces of text for every length from 17 to 127 on a Colab T4: 2,220 whole chunks, 0 differ (`results/audit_colab.json`)

### Over the whole envelope (simulated)

The two public traces are only two points of what a hidden trace can look like, so 240 generated traces run on the simulated clock with the Colab costs and the noise measured there (`results/robustness/envelope_sim.json`). These are simulated numbers, on the public traces the simulator is within 5% of the measured medians. Points are the mean over 120 traces per kind, 20 is the maximum:

| | Burst points | Pressure points | Pressure traces below 2x |
| --- | --- | --- | --- |
| v1 (G = 210 ms) | 18.10 | 17.50 | 79 of 120 |
| v1-ablation | 17.00 | 19.30 | 58 of 120 |
| `no-sched`: reference order with the prefix cache | 17.83 | 19.01 | 55 of 120 |
| gap limit 60 ms + 20 ms per stream, median cost guess | 18.13 | 18.67 | 78 of 120 |

The same traces with the measured chunk times of the graphs (`results/robustness/chunks_sim.json`):

| | Burst points | Pressure points | Pressure traces below 2x |
| --- | --- | --- | --- |
| G = 210 ms with chunk graphs | 19.00 | 17.46 | 82 of 120 |
| gap limit 60 ms + 20 ms per stream, median cost guess, chunk graphs | 19.08 | 18.18 | 89 of 120 |
| `no-sched+chunks`: reference order, prefix cache, chunk graphs | 18.76 | 19.26 | 45 of 120 |

The submitted engine on the same traces. Its short chunks need times too, so here all chunk times come from the bit test on the Kaggle T4 (`results/robustness/engine_sim.json`):

| | Burst points | Pressure points | Pressure traces below 2x |
| --- | --- | --- | --- |
| **`optimized`** | 19.06 | 19.36 | 35 of 120 |
| `no-sched+chunks`: only the full chunks as graphs | 18.59 | 19.24 | 45 of 120 |
| `optimized` with the scheduler, G = 190 ms | 18.87 | 18.25 | 58 of 120 |

- On the simulated clock a chunk counts with its whole time, so the scheduler guesses right there. The reference order still gets the most points, because on Pressure its gap is already close to the smallest possible one. That and the T4 runs are the reason why the scheduler is off now
- A fixed G is too loose on small traces. With 5 or 6 requests the median worst gap is 278 ms for the baseline, 195 ms for v1 and 135 ms for v1-ablation, so a gap that may grow to 210 ms can't be 2x better there. The lowest simulated Pressure ratio of v1 is 0.90x
- Every token of every engine setting was equal to the oracle of the tiny model that runs behind the simulated clock and no rule was broken

### Over the envelope on a real T4

32 other traces from the same generator with the real model: 374 requests, 15 of them have an EOS token inside their output. First the submitted engine on the same Colab T4 as the practice run (`results/robustness/engine_colab.json`). Every setting has 0 wrong tokens and 0 broken rules and after every replay the same 3311.5 MiB are still in use, so nothing leaks from one replay to the next. Points are the mean over 16 traces per kind, 20 is the maximum:

| | Burst points | Pressure points | Median ratio, Burst and Pressure |
| --- | --- | --- | --- |
| **`optimized`** | 17.69 | 18.68 | 1.96x and 2.03x |
| `ablation`: no graphs | 11.35 | 9.19 | 1.04x and 0.97x |
| next forward launched early | 17.76 | 18.87 | 2.01x and 2.05x |

- A trace gets 20 points from 2x on. 9 of 16 Burst and 8 of 16 Pressure traces stay below that. The lowest ratios are 0.97x on a Burst trace with 2 requests and 1.35x on a Pressure trace where the baseline's worst gap is only 171 ms
- With one or two requests a first token waits only for its own chunks, so there is nothing to win from faster decodes. On the 11 Burst traces with more than 6 requests the median is 2.11x
- The makespan is 53% of the baseline's in the median trace
- Early launch is a bit better on 24 of 32 traces but it adds only 0.3 of 70 points
- 32 more traces with another seed (`results/robustness/engine_colab_seed1.json`, 399 requests) are all exact too and give 18.42 and 19.36 points. Over all 64 traces `optimized` gets 37.1 of the 40 points for speed

The first version and the scheduler settings on a Kaggle T4, the same 32 traces and the 3 worst cases (`results/robustness/envelope_kaggle.json`, `worst_kaggle.json`). Also 0 wrong tokens, 0 broken rules and always 2970.7 MiB after a replay:

| | Burst points | Pressure points |
| --- | --- | --- |
| v1 (G = 210 ms) | 18.06 | 13.30 |
| v1-ablation | 14.96 | 16.04 |
| `no-sched` | 15.88 | 15.41 |
| gap limit 60 ms + 20 ms per stream, median cost guess | 17.14 | 13.92 |

- Here the sum of the two is nearly the same for all four orders (31.0 to 31.4). What the scheduler wins on Burst it loses on Pressure
- No setting gets 2x on a Pressure trace here because Kaggle's faster CPU helps the eager baseline and not us. On two traces where the baseline gap is under 200 ms v1 is even slower than the baseline (0.79x and 0.93x)
- The simulator with the Kaggle costs gives 30.6 to 31.1 for the same 32 traces, so it is definately good enough to compare settings
- The slowest valid trace (24 prompts of 768 tokens, 64 outputs each, all released at 5,000 ms) ends after 45.7 s, 1.97x inside the 90 s limit. With all prompts released at 0 it takes 39.8 s

### Batched decode and mixed batches

One forward for all streams or for a chunk plus all streams is much faster, but on the T4 every row gets other bits than alone (drift up to 0.049, `results/partb/bits_colab.json`). 34 traces on a Kaggle T4 show what that does to the tokens (`results/partb/traces_kaggle.json`). A trace with a wrong token gets no points for speed:

| | Traces with a wrong token | Points of 70 | The same if no token was wrong |
| --- | --- | --- | --- |
| v1 | 0 of 34 | 61.45 | 61.45 |
| batched decode, G = 210 ms | 7 | 54.77 | 61.59 |
| batched decode, G = 120 ms | 6 | 59.75 | 66.89 |
| mixed batches, 128 prompt tokens | 10 | 55.36 | 67.93 |
| mixed batches, 256 prompt tokens | 11 | 54.26 | 68.05 |

So both stay off in the submitted setting

### The margin guard and draft tokens

A guard can catch such tokens. It uses a token only if its logit is more than 6 fp16 steps above the second one, that is twice the largest drift of the audit. Else the request goes back to its last clean KV and runs its tokens again one by one in the oracle's shape, so the token it gets then is the exact one

Draft tokens save forwards in another way: one forward checks up to 7 guesses, copied from the prompt and the output so far or made by Qwen2.5-0.5B. That forward changes bits too (audit T9). All of it on 34 traces on a Colab T4, the two public ones and the first 32 from above (`results/partb/guard_colab.json`):

| | Traces with a wrong token | Guard events | Burst points | Pressure points | Points of 70 |
| --- | --- | --- | --- | --- | --- |
| **`optimized`** | 0 |  | 17.93 | 18.85 | 66.78 |
| draft tokens from the text, no guard | 4 |  | 17.41 | 16.43 | 63.63 |
| draft tokens from the text, guard | 0 | 100 | 18.10 | 15.72 | 63.82 |
| draft tokens from the 0.5B model, guard | 0 | 87 | 15.01 | 12.19 | 57.19 |
| batched decode, G = 120 ms, guard | 0 | 177 | 16.82 | 12.61 | 59.43 |
| mixed batches, 128 prompt tokens, guard | 1 | 189 | 17.13 | 11.76 | 58.71 |

- `optimized` has the most points, so none of this is in it
- Draft tokens from the text are the fastest by far: all traces together need 44% of the time that `optimized` needs. But a clock gives no more points after 2x and 4 traces get a wrong token
- With the guard these tokens are right. It fires 100 times in 12,443 tokens and the request runs 9.6 forwards again on average, the longest replay has 48. The stream gives no new token in that time, so the worst gap gets longer: on the public Pressure trace the ratio falls from 3.04x to 1.20x, `optimized` has 2.31x in this run
- The 0.5B model needs more time than it saves (327 s for all traces, `optimized` 306 s), because every guess is a forward of its own
- The guard is no proof. One wrong token of the mixed batches had a margin above the limit. its prompt is a single special token and the drift behind the limit was measured on normal text
- One forward with draft tokens from the text gives 6.2 tokens. 65% of them are right on the public prompts, 80% on other pieces of the same text and 85% on random ids, most likely becuase the model repeats itself there. The 0.5B model is right more often (79% to 99%, only 34% on special and unused ids), but with three or four streams it makes only one guess at a time and with more of them none, so a forward gives 2.3 tokens (`results/partb/drafts_colab.json`)

### Everything that was tried

| | Same bits as the oracle | Burst ratio | Pressure ratio | In `optimized` |
| --- | --- | --- | --- | --- |
| CUDA graphs for decodes and chunks | yes (T4, T11) | 2.34x, without 1.17x | 2.40x, without 1.04x | yes |
| exact prefix cache | yes | 2.25x, without 1.93x | 2.16x, without 2.27x | yes |
| two-clock scheduler, G = 190 ms | yes | 2.27x, without 2.25x | 2.28x, without 2.16x | no, fewer points on 240 simulated traces |
| next forward launched early | yes | 2.31x, without 2.25x | 2.27x, without 2.16x | no, the gain on Burst is smaller than the noise |
| equal prompts share their output | yes | 2.52x, without 2.25x | 2.24x, without 2.16x | no, not clear if it is allowed |
| draft tokens from the text, guard | no (T9) | 3.36x, without 1.93x | 2.01x, without 2.31x | no, a replay stops the stream |
| draft tokens from the 0.5B model, guard | no (T9) | 1.48x, without 1.93x | 1.04x, without 2.31x | no, slower |
| batched decode, G = 120 ms, guard | no (T6) | 1.94x, without 1.93x | 1.67x, without 2.31x | no, too many replays |
| mixed batches, guard | no (T7) | 2.14x, without 1.93x | 1.44x, without 2.31x | no, a wrong token got through |

The first row is the practice run, the next four are from the public traces in `results/ablations/engine_colab.json` and the last four are the median ratios of the 34 traces. All on a Colab T4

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
| T11 | a chunk of c tokens whose row-wise parts compute extra rows that nobody reads vs the same chunk alone, per op for 1 to 127 tokens and as whole chunks for every length that has graphs |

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

Prefill chunks run as graphs in the same way, with the model's own attention mask in between and lm_head on all rows like in the oracle's call. A full chunk has 128 rows in every part. A shorter one takes the next bigger of 10 row counts (`ROWS` in `engine/executor.py`) and one of up to 16 tokens goes through the model. The test runs every chunk of the prompts both ways, compares its logits rows and the whole KV and lets a few graph decodes follow, because all graphs share one memory pool:

```bash
python audit/lean_bitwise.py --chunks
```

The cost table gets the wall time of the three decode paths (`model(...)`, lean and graph) and a profile of one graph decode, without measuring the rest again:

```bash
python bench/profile_costs.py --only-paths
```

The engine (`engine/core.py`) takes the arrivals, admits them FIFO into 8 slots, asks a policy for the next forward of one request and emits a token as soon as a forward gives one. Timed next to the baseline it also writes one JSON line per forward to `<out>_traces.jsonl`, wich `bench/plot_timeline.py` draws as a timeline:

```bash
python bench/run_practice.py --variants baseline,v1-ablation --out results/runs/ablation_kaggle.json
```

The two-clock scheduler needs G. `sim/sweep.py` runs our engine on the simulated clock for every G of a grid and for the baseline order, with and without the prefix cache, 15 times per point with the forward noise measured in the ablation traces. it picks the G whose lower worst-seed ratio of the two traces is highest (CPU):

```bash
python sim/sweep.py
python sim/sweep.py --costs results/costs/colab_costs.json --decode-from results/costs/kaggle_costs.json --baseline results/runs/baseline_colab.json
```

Each part of v1 can be switched off on its own for checks: `no-prefix` is the scheduler without the prefix cache and `no-sched` the prefix cache with the reference order:

```bash
python bench/run_practice.py --variants v1,no-prefix,no-sched,v1-ablation --rounds 1 --out results/runs/switches_kaggle.json
```

20 synthetic traces inside the envelope of the brief (chunk edges, shared prefixes, near matches, outputs 1 to 64), both variants through the practice driver and every token against the oracle (T4):

```bash
python bench/synthetic.py
```

Traces over the whole envelope of the brief. The first command runs 240 of them and 3 worst cases on the simulated clock (CPU), the second runs 32 others and the worst cases on a T4 and compares every token with the oracle:

```bash
python sim/envelope_sim.py
python bench/run_envelope.py
```

G sweep and extra ablations on both public traces (T4), then the figure from the result file (no GPU). With `--chunks` it compares the scheduler and the reference order with and without the chunk graphs and sweeps G again. With `--engine` it takes the submitted engine and changes one part at a time:

```bash
python bench/run_ablations.py
python bench/run_ablations.py --plot results/ablations/public_colab.json
python bench/run_ablations.py --chunks
python bench/run_ablations.py --plot results/ablations/chunks_colab.json
python bench/run_ablations.py --engine
```

The same two questions on the simulated clock, with the chunk times of the bit test (CPU):

```bash
python sim/sweep.py --costs results/costs/colab_costs.json --baseline results/v1/practice.json --traces results/v1/practice_traces.jsonl --traces-costs results/costs/colab_costs.json --chunks results/sim/chunk_times_colab.json
python sim/envelope_sim.py --settings v1,no-sched,v1+chunks,no-sched+chunks,v1+g60+n20+med+chunks,v1+g45+n20+med+chunks --chunks results/sim/chunk_times_colab.json --out results/robustness/chunks_sim.json
python sim/envelope_sim.py --settings optimized,no-sched+chunks,optimized+sched+g190 --chunks results/chunk_bitwise_kaggle.json --out results/robustness/engine_sim.json
```

All result tables in one file, `results/tables.md`, made from the raw JSON files (no GPU):

```bash
python bench/tables.py
```

Timeline of a replay from its trace file, with the forwards inside the worst gap and thier reason codes (no GPU):

```bash
python bench/plot_timeline.py results/practice_traces.jsonl --workload pressure --round 2
```

It takes any settings of one trace file, for example `--variants optimized,optimized+pipe` with the file that `bench/run_ablations.py --engine` leaves in `results/tmp/`

Every switch of the engine is in `engine/config.py`. The list `V1` there is the first version and `SUBMITTED` is what `optimized` changes: scheduler off, all chunks as graphs. The run scripts also take names with changed values, for example `v1+g190` is G = 190 ms, `no-sched+chunks` the reference order with graphs for the full chunks only, `optimized+sched` the submitted engine with the scheduler and `mixed+c256` a mixed chunk of 256 prompt tokens

Batched decode and mixed batches compute several requests in one forward. That changes bits (audit T6 and T7), so they are experiments only. This measures their drift, their flips and their cost and then runs them inside the engine (T4). With the measured costs the simulator can compare settings of G and of the chunk size (CPU):

```bash
python audit/batch_bits.py
python bench/run_envelope.py --no-worst --public --variants baseline,v1,batched,mixed --out results/partb/traces_kaggle.json
python sim/envelope_sim.py --settings v1,batched,batched+g120,mixed,mixed+c256 --bits results/partb/bits_colab.json --out results/partb/envelope_sim.json
```

Some more switches that are off in the submitted setting:

- `+guard`: a token from a forward with other bits is only used if its logit is more than 6 fp16 steps above the second one (twice the largest drift in the audit). Else the request goes back to its last clean KV and runs its tokens again one by one in the oracle's shape, that gives the exact token. The limit comes from measured drift and is no proof, so wrong tokens that got through are counted
- `+lookup`: draft tokens copied from the prompt or the output, wherever the last 3, 2 or 1 tokens occured before. One forward checks up to 7 of them. No second model needed, but the forward has another shape than single decodes (audit T9), so it needs the guard
- `+draft`: the same with draft tokens from Qwen2.5-0.5B
- `+twins`: requests with the same prompt share their output tokens. Every token is still computed once, by the first of them
- `+pipe`: the next forward is launched while the last one still runs, so the GPU does not wait for the CPU after every token

The last two keep the bits. The first command runs the submitted engine on the 3 worst cases, the second one on 32 generated traces and the third one on 32 more with another seed. The fourth one runs everything that needs the guard and the last one counts how many draft tokens are right for each kind of prompt (T4):

```bash
python bench/run_envelope.py --n 0 --variants optimized,ablation,optimized+pipe --out results/robustness/engine_worst_kaggle.json
python bench/run_envelope.py --no-worst --variants baseline,optimized,ablation,optimized+pipe --out results/robustness/engine_colab.json
python bench/run_envelope.py --no-worst --seed 1 --variants baseline,optimized --out results/robustness/engine_colab_seed1.json
python bench/run_envelope.py --no-worst --public --variants baseline,optimized,optimized+lookup,optimized+lookup+guard,optimized+draft+guard,batched+g120+guard,mixed+guard --out results/partb/guard_colab.json
python bench/run_envelope.py --no-worst --public --variants optimized+lookup,optimized+draft --out results/partb/drafts_colab.json
```

A small fixed trace of 4 short Burst requests and one of 4 streams with 2 long prompts, to see the engine at work. It prints when every token came, compares the tokens with the oracle and shows the forwards inside the worst gap (T4):

```bash
python bench/live_check.py
```

`notebooks/gpu_runner.ipynb` runs these steps on Colab or Kaggle and `notebooks/live_check.ipynb` runs only the two small traces. CPU tests:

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
- `notebooks/live_check.ipynb`: the small trace and where to look in the code
- `audit/`: the numerics audit. `common.py` holds the prompts and the bit compare, `t1_determinism.py` to `t11_padded_rows.py` are the tests, `run_audit.py` runs them with one model load and `plots.py` makes the figures and the flip risk table
- `bench/profile_costs.py`: the cost table, measured on a T4
- `engine/costs.py`: reads the cost table, as straight lines between the measured points or as simple fitted formulas
- `sim/sim.py`: the simulator. A fake model moves a simulated clock by the cost of each forward, the real driver and engine code run on top of it
- `engine/lean.py`: the lean decode forward (part A, attention and part B for every layer) and the cos/sin table made by the model's own rotary module
- `audit/lean_bitwise.py`: the lean decode against `model(...)` bit for bit, plus the time per step of both. With `--graphs` it tests the graph decode the same way and with `--chunks` the graph prefill
- `engine/executor.py`: runs one forward for one request in the oracle's shape, decodes and prefill chunks as CUDA graphs. Without the `chunk_graphs` switch chunks go through the normal model forward (`EagerExecutor` uses plain `model(...)` calls for both)
- `engine/kvcache.py`: every request's own KV in the oracle's layout, why there is no paging and the exact prefix cache (`PrefixCache`)
- `engine/policy.py`: picks the next forward. `BaselineOrderPolicy` hands out the reference engine's order one forward at a time and `TwoClockPolicy` is the two-clock scheduler
- `engine/trace.py`: the trace log. One row per forward, admissions, releases, counters and the worst gap of every stream with the longest forward inside it
- `engine/core.py`: the engine: queue, admission, prefix reuse, one forward per step, commit and slot release
- `submission.py`: `make_engine(context, variant)` for the judge, plus `build()` that makes an engine from the switches
- `sim/sweep.py`: the G sweep on the simulated clock
- `sim/envelope_sim.py`: many envelope traces on the simulated clock, with a tiny model behind it so the tokens are checked too
- `engine/config.py`: every switch, the submitted values and what a switch does to the bits
- `engine/batch.py`: batched decode and mixed batches, off in the submitted setting
- `engine/guard.py`: the margin guard with its replay
- `engine/draft.py`: draft tokens from the request's own text or from the 0.5B model
- `engine/pipeline.py`: the engine that launches the next forward early
- `audit/batch_bits.py`: drift, flips and cost of batched decode and mixed batches
- `bench/envelope.py`: the trace generator for the whole envelope and the worst cases
- `bench/run_envelope.py`: runs those traces on a T4 and checks tokens, rules, time limit and memory
- `bench/run_ablations.py`: the G sweep and the ablations on the public traces
- `bench/plot_timeline.py`: timeline figure of a replay
- `bench/tables.py`: writes `results/tables.md` from the raw result files
- `bench/live_check.py`: the small fixed trace with a readable output
- `bench/synthetic.py`: quick synthetic traces and the token check against the oracle
- `results/env/`: saved environment records
- `results/oracle/`: oracle and baseline check on the public prompts
- `results/runs/`: timed runs (raw results, meta files and engine traces)
- `results/practice.json`: the latest full practice run, with its `_meta.json` and `_traces.jsonl`. `results/v1/` keeps the one of the first version, the simulator takes its noise from there
- `results/synthetic/`: the synthetic trace check
- `results/sim/`: simulator checks, the G sweep and the chunk times from an earlier bit test that the simulator uses
- `results/robustness/`: the envelope runs
- `results/ablations/`: the G sweeps and the ablations on the public traces
- `results/partb/`: everything that changes bits, measured and simulated
- `tests/`: CPU tests with a tiny random Qwen2 and fake models (includes the kit's adapter canary)
