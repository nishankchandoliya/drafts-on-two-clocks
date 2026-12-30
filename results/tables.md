# Result tables

Made by `python bench/tables.py` from the raw files in `results/`

## Practice run

`practice.json`: colab, commit 9de2da1, 2026-12-30 06:49:17 UTC, 3 rounds, median [min, max]. exact is the lowest share of right requests of a round

| trace | setting | exact | makespan ms | p95 TTFT ms | p95 worst gap ms | peak MiB | scored ratio | points |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| burst | `baseline` | 1.000 | 13005.2 [12891.1, 13235.1] | 9325.2 [9250.1, 9571.9] |  | 3429 | 1.00x | 10.00 |
| burst | `optimized` | 1.000 | 6332.1 [6118.8, 6470.2] | 3982.8 [3820.5, 4032.5] |  | 3485 | 2.34x | 20.00 |
| burst | `ablation` | 1.000 | 12248.4 [12185.3, 12323.0] | 7965.6 [7951.3, 8001.1] |  | 3512 | 1.17x | 11.71 |
| pressure | `baseline` | 1.000 | 15097.4 [15009.1, 15474.9] | 13544.0 [13476.6, 13647.0] | 459.9 [373.2, 463.4] | 3443 | 1.00x | 10.00 |
| pressure | `optimized` | 1.000 | 8101.1 [7848.6, 8199.7] | 7026.8 [6766.4, 7104.9] | 191.9 [178.5, 197.0] | 3592 | 2.40x | 20.00 |
| pressure | `ablation` | 1.000 | 14451.8 [14349.6, 14550.7] | 12729.1 [12645.5, 12809.4] | 443.4 [387.6, 469.1] | 3614 | 1.04x | 10.37 |

## Inside the worst gap on Pressure

Times from the engine's log. A chunk in the middle of a prompt is only queued, so with graphs its time is shorter than what the GPU needs for it and the next decode waits longer

| setting | round | stream | worst gap ms | decodes in it | chunks in it | slowest chunk in it ms | median decode ms | median chunk ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `optimized` | 0 | s0 | 178.5 | 7 | 1 | 31.1 | 22.1 | 9.6 |
| `optimized` | 1 | s0 | 197.0 | 7 | 1 | 31.8 | 22.7 | 11.8 |
| `optimized` | 2 | s2 | 191.9 | 7 | 1 | 16.3 | 22.5 | 12.1 |
| `ablation` | 0 | s0 | 387.6 | 6 | 1 | 39.7 | 38.0 | 37.8 |
| `ablation` | 1 | s0 | 469.1 | 7 | 1 | 57.3 | 37.7 | 36.8 |
| `ablation` | 2 | s0 | 443.4 | 7 | 1 | 56.6 | 38.2 | 37.4 |

## One part changed at a time

`ablations/engine_colab.json`: colab, commit 2131b9a, 2026-12-29 08:55:06 UTC, 3 rounds, median [min, max]. exact is the lowest share of right requests of a round

| trace | setting | exact | makespan ms | p95 TTFT ms | p95 worst gap ms | peak MiB | scored ratio | points |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| burst | `baseline` | 1.000 | 13318.1 [12990.7, 13572.1] | 9378.6 [9149.8, 9787.4] |  | 3445 | 1.00x | 10.00 |
| burst | `optimized` | 1.000 | 6604.6 [6321.7, 6680.5] | 4163.7 [3984.7, 4242.3] |  | 3501 | 2.25x | 20.00 |
| burst | `ablation` | 1.000 | 12342.1 [12114.8, 12646.9] | 7643.4 [7599.4, 8096.8] |  | 3528 | 1.23x | 12.27 |
| burst | `optimized+noprefix` | 1.000 | 6906.9 [6617.8, 6914.8] | 4868.9 [4595.2, 4871.0] |  | 3418 | 1.93x | 19.26 |
| burst | `optimized+sched` | 1.000 | 6583.3 [6408.3, 6639.4] | 4256.5 [4078.4, 4284.0] |  | 3502 | 2.20x | 20.00 |
| burst | `optimized+sched+g190` | 1.000 | 6579.1 [6470.7, 6595.2] | 4135.1 [3995.4, 4228.9] |  | 3503 | 2.27x | 20.00 |
| burst | `v1` | 1.000 | 6745.4 [6659.7, 6816.4] | 4376.9 [4261.5, 4641.4] |  | 3528 | 2.14x | 20.00 |
| burst | `optimized+twins` | 1.000 | 5608.3 [5576.5, 5659.4] | 3723.2 [3722.1, 3805.8] |  | 3515 | 2.52x | 20.00 |
| burst | `optimized+pipe` | 1.000 | 6448.5 [6427.5, 6466.6] | 4060.4 [4044.4, 4065.7] |  | 3495 | 2.31x | 20.00 |
| burst | `optimized+pipe+twins` | 1.000 | 5495.7 [5495.2, 5567.0] | 3667.0 [3665.3, 3719.7] |  | 3509 | 2.56x | 20.00 |
| pressure | `baseline` | 1.000 | 15246.8 [14783.4, 15318.1] | 13684.3 [13281.7, 13772.7] | 424.6 [422.8, 440.3] | 3459 | 1.00x | 10.00 |
| pressure | `optimized` | 1.000 | 8351.7 [8324.3, 8421.0] | 7240.3 [7212.3, 7300.6] | 196.3 [193.6, 205.8] | 3608 | 2.16x | 20.00 |
| pressure | `ablation` | 1.000 | 14700.8 [14290.4, 14758.0] | 12776.7 [12556.7, 12784.3] | 430.9 [412.7, 436.2] | 3631 | 0.99x | 9.85 |
| pressure | `optimized+noprefix` | 1.000 | 8397.3 [8326.2, 8478.3] | 7417.8 [7358.7, 7494.0] | 187.1 [185.0, 198.7] | 3432 | 2.27x | 20.00 |
| pressure | `optimized+sched` | 1.000 | 8286.7 [8281.0, 8319.3] | 6203.3 [6078.1, 6231.6] | 204.6 [199.5, 213.2] | 3631 | 2.08x | 20.00 |
| pressure | `optimized+sched+g190` | 1.000 | 8310.0 [8297.3, 8351.7] | 7184.6 [7183.5, 7222.8] | 186.4 [185.8, 187.7] | 3592 | 2.28x | 20.00 |
| pressure | `v1` | 1.000 | 8672.2 [8546.4, 8754.7] | 7592.8 [7311.6, 7706.9] | 206.8 [199.0, 211.4] | 3633 | 2.05x | 20.00 |
| pressure | `optimized+twins` | 1.000 | 8311.1 [8276.0, 8354.9] | 7196.5 [7178.6, 7247.1] | 189.3 [189.2, 191.8] | 3719 | 2.24x | 20.00 |
| pressure | `optimized+pipe` | 1.000 | 8194.6 [8173.3, 8246.2] | 7104.1 [7083.5, 7155.0] | 187.3 [187.2, 192.3] | 3595 | 2.27x | 20.00 |
| pressure | `optimized+pipe+twins` | 1.000 | 8187.6 [8186.9, 8244.0] | 7097.7 [7095.1, 7149.3] | 187.2 [187.0, 189.4] | 3705 | 2.27x | 20.00 |

## A prefill chunk through the model and as graphs

p50 wall time in ms (`chunk_bitwise_<place>.json`)

| place | chunk | model | graphs | chunks |
| --- | --- | --- | --- | --- |
| colab | 128 tokens, 0 before | 46.2 | 31.1 | 73 |
| colab | 128 tokens, 128 before | 39.1 | 30.1 | 58 |
| colab | 128 tokens, 256 before | 38.9 | 32.2 | 51 |
| colab | 128 tokens, 384 before | 39.0 | 32.3 | 45 |
| colab | 128 tokens, 512 before | 39.9 | 34.2 | 32 |
| colab | 128 tokens, 640 before | 38.3 | 33.4 | 29 |
| colab | short, 27 rows | 39.1 | 26.8 | 4 |
| colab | short, 32 rows | 53.5 | 25.1 | 2 |
| colab | short, 50 rows | 46.2 | 26.5 | 8 |
| colab | short, 58 rows | 44.9 | 26.7 | 3 |
| colab | short, 64 rows | 47.2 | 26.6 | 5 |
| colab | short, 78 rows | 43.5 | 29.9 | 4 |
| colab | short, 100 rows | 39.8 | 29.8 | 9 |
| colab | short, 104 rows | 38.7 | 28.3 | 1 |
| colab | short, 128 rows | 49.2 | 31.0 | 4 |
| kaggle | 128 tokens, 0 before | 48.1 | 31.7 | 73 |
| kaggle | 128 tokens, 128 before | 39.8 | 30.6 | 58 |
| kaggle | 128 tokens, 256 before | 40.3 | 33.2 | 51 |
| kaggle | 128 tokens, 384 before | 39.9 | 33.2 | 45 |
| kaggle | 128 tokens, 512 before | 40.4 | 34.9 | 32 |
| kaggle | 128 tokens, 640 before | 39.9 | 34.5 | 29 |
| kaggle | short, 27 rows | 41.4 | 27.0 | 4 |
| kaggle | short, 32 rows | 44.2 | 25.2 | 2 |
| kaggle | short, 50 rows | 42.9 | 26.3 | 8 |
| kaggle | short, 58 rows | 41.2 | 28.0 | 3 |
| kaggle | short, 64 rows | 48.8 | 26.9 | 5 |
| kaggle | short, 78 rows | 46.1 | 30.5 | 4 |
| kaggle | short, 100 rows | 42.8 | 30.5 | 9 |
| kaggle | short, 104 rows | 40.4 | 28.7 | 1 |
| kaggle | short, 128 rows | 44.8 | 31.4 | 4 |

## One decode by the length of its KV

median wall time in ms (`costs/<place>_costs.json`), the last column is the GPU time without launch gaps

| place | KV tokens | model | lean | graphs | graphs, GPU only |
| --- | --- | --- | --- | --- | --- |
| colab | 1 | 58.4 | 38.1 | 18.4 | 17.0 |
| colab | 32 | 40.3 | 37.9 | 18.7 | 17.3 |
| colab | 128 | 38.5 | 37.6 | 18.9 | 17.6 |
| colab | 256 | 38.3 | 36.8 | 19.5 | 17.9 |
| colab | 384 | 65.8 | 49.7 | 20.4 | 18.7 |
| colab | 512 | 56.8 | 38.3 | 21.1 | 19.5 |
| colab | 640 | 39.5 | 36.3 | 21.9 | 20.2 |
| colab | 768 | 39.6 | 37.3 | 22.6 | 20.9 |
| colab | 831 | 40.5 | 37.6 | 23.0 | 21.3 |
| kaggle | 1 | 38.1 | 36.0 | 18.6 | 17.1 |
| kaggle | 32 | 37.0 | 36.1 | 19.0 | 17.2 |
| kaggle | 128 | 37.7 | 35.6 | 19.3 | 17.6 |
| kaggle | 256 | 38.4 | 35.9 | 19.7 | 18.0 |
| kaggle | 384 | 37.7 | 35.6 | 20.8 | 18.8 |
| kaggle | 512 | 37.9 | 36.1 | 21.4 | 19.5 |
| kaggle | 640 | 38.2 | 36.8 | 22.3 | 20.2 |
| kaggle | 768 | 37.5 | 36.4 | 23.0 | 21.0 |
| kaggle | 831 | 37.8 | 36.7 | 23.4 | 21.3 |

## Generated traces on a T4

Means over the traces. A trace with a wrong token gets no points for speed

| file | commit | setting | traces | wrong requests | traces with a broken rule | Burst points | Pressure points | of 70 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `robustness/envelope_kaggle.json` | 7e49886 | `v1` | 32 | 0 | 0 | 18.06 | 13.30 | 61.35 |
| `robustness/envelope_kaggle.json` | 7e49886 | `v1-ablation` | 32 | 0 | 0 | 14.96 | 16.04 | 61.00 |
| `robustness/envelope_kaggle.json` | 7e49886 | `no-sched` | 32 | 0 | 0 | 15.88 | 15.41 | 61.30 |
| `robustness/envelope_kaggle.json` | 7e49886 | `v1+g60+n20+med` | 32 | 0 | 0 | 17.14 | 13.92 | 61.06 |
| `partb/traces_kaggle.json` | 7e49886 | `v1` | 34 | 0 | 0 | 18.02 | 13.43 | 61.45 |
| `partb/traces_kaggle.json` | 7e49886 | `batched` | 34 | 8 | 0 | 14.82 | 10.55 | 54.77 |
| `partb/traces_kaggle.json` | 7e49886 | `batched+g120` | 34 | 6 | 0 | 14.74 | 15.40 | 59.75 |
| `partb/traces_kaggle.json` | 7e49886 | `mixed` | 34 | 10 | 0 | 14.48 | 11.68 | 55.36 |
| `partb/traces_kaggle.json` | 7e49886 | `mixed+c256` | 34 | 11 | 0 | 16.10 | 9.02 | 54.26 |
| `robustness/engine_colab.json` | 9de2da1 | `optimized` | 32 | 0 | 0 | 17.69 | 18.68 | 66.37 |
| `robustness/engine_colab.json` | 9de2da1 | `ablation` | 32 | 0 | 0 | 11.35 | 9.19 | 50.54 |
| `robustness/engine_colab.json` | 9de2da1 | `optimized+pipe` | 32 | 0 | 0 | 17.76 | 18.87 | 66.63 |
| `robustness/engine_colab_seed1.json` | 9de2da1 | `optimized` | 32 | 0 | 0 | 18.42 | 19.36 | 67.78 |
| `partb/guard_colab.json` | 9de2da1 | `optimized` | 34 | 0 | 0 | 17.93 | 18.85 | 66.78 |
| `partb/guard_colab.json` | 9de2da1 | `optimized+lookup` | 34 | 4 | 0 | 17.41 | 16.43 | 63.63 |
| `partb/guard_colab.json` | 9de2da1 | `optimized+lookup+guard` | 34 | 0 | 0 | 18.10 | 15.72 | 63.82 |
| `partb/guard_colab.json` | 9de2da1 | `optimized+draft+guard` | 34 | 0 | 0 | 15.01 | 12.19 | 57.19 |
| `partb/guard_colab.json` | 9de2da1 | `batched+g120+guard` | 34 | 0 | 0 | 16.82 | 12.61 | 59.43 |
| `partb/guard_colab.json` | 9de2da1 | `mixed+guard` | 34 | 1 | 0 | 17.13 | 11.76 | 58.71 |

## The guard and the draft tokens

`partb/guard_colab.json`

| setting | wrong requests | guard events | events per 1,000 tokens | forwards per replay | draft tokens | accepted |
| --- | --- | --- | --- | --- | --- | --- |
| `optimized+lookup` | 4 |  |  |  | 10557 | 81% |
| `optimized+lookup+guard` | 0 | 100 | 8.0 | 9.6 | 10650 | 81% |
| `optimized+draft+guard` | 0 | 87 | 7.0 | 6.6 | 3210 | 89% |
| `batched+g120+guard` | 0 | 177 | 14.2 | 7.6 |  |  |
| `mixed+guard` | 1 | 189 | 15.2 | 7.8 |  |  |

## Draft tokens by the kind of prompt

`partb/drafts_colab.json`, without the guard. A check is one forward over the last token and its draft tokens

| setting | prompt | checks | draft tokens | accepted | tokens per check |
| --- | --- | --- | --- | --- | --- |
| `optimized+lookup` | aligned | 134 | 879 | 83% | 6.42 |
| `optimized+lookup` | eos | 170 | 1093 | 84% | 6.42 |
| `optimized+lookup` | identical | 172 | 1105 | 87% | 6.59 |
| `optimized+lookup` | near-early | 71 | 449 | 87% | 6.52 |
| `optimized+lookup` | near-last | 80 | 515 | 73% | 5.70 |
| `optimized+lookup` | near-middle | 42 | 268 | 66% | 5.21 |
| `optimized+lookup` | nonaligned | 125 | 793 | 95% | 7.05 |
| `optimized+lookup` | public | 80 | 522 | 65% | 5.21 |
| `optimized+lookup` | random | 149 | 904 | 85% | 6.17 |
| `optimized+lookup` | special | 107 | 696 | 71% | 5.63 |
| `optimized+lookup` | text | 514 | 3333 | 80% | 6.20 |
| `optimized+draft` | aligned | 184 | 254 | 96% | 2.32 |
| `optimized+draft` | eos | 242 | 350 | 84% | 2.21 |
| `optimized+draft` | identical | 195 | 263 | 91% | 2.23 |
| `optimized+draft` | near-early | 67 | 76 | 99% | 2.12 |
| `optimized+draft` | near-last | 133 | 179 | 88% | 2.19 |
| `optimized+draft` | near-middle | 44 | 77 | 95% | 2.66 |
| `optimized+draft` | nonaligned | 175 | 233 | 99% | 2.31 |
| `optimized+draft` | public | 77 | 126 | 79% | 2.30 |
| `optimized+draft` | random | 245 | 367 | 86% | 2.29 |
| `optimized+draft` | special | 44 | 80 | 34% | 1.61 |
| `optimized+draft` | text | 766 | 1264 | 92% | 2.52 |

## Numerics audit

Colab T4 (`audit_colab.json`)

| test | same bits | result |
| --- | --- | --- |
| T1 | yes | same process: 0/666 rows differ; new process: 0 rows differ |
| T2 | no | 91/93 chunk rows differ, max abs 0.015625, 0 first-token flips |
| T3 | yes | variants with differences: none; sdpa_math_kernel: 98/260 differ, fp16_reduction_off: 196/260 differ |
| T4 | yes | split vs model: 0 differ; graph vs eager: part A 0/504, part B 0/168 differ |
| T5 | yes | first_chunk: 0/84 differ, later_chunk: 0/189 differ, decode: 0/1917 differ |
| T6 | no | ops with row differences: ['down_proj', 'gate_proj', 'input_layernorm', 'k_proj', 'lm_head', 'o_proj', 'post_attention_layernorm', 'q_proj', 'up_proj', 'v_proj']; harness 0/8; end to end 35/35 logits rows differ (max 0.03125), 0 flips |
| T7 | no | per op: decode rows 6824/9144 differ, chunk rows 1576/2032; harness 0/9; end to end: chunk 8/8, decode 36/36 (max 0.0390625), 0 flips |
| T8 | no | first-token rows differ: 16: 8/8, 32: 8/8, 64: 8/8, 256: 8/8, 512: 8/8, 768: 8/8 |
| T9 | no | rows differ: k=1: 12/12, k=2: 18/18, k=3: 24/24, k=4: 30/30, k=5: 36/36, k=6: 42/42, k=7: 48/48 |
| T10 | - | 666 rows, smallest margin 0 (0 fp16 steps), median 4.719; rows within 2 steps: 11 |
| T11 | yes | 10 chunk graphs for 17-127 tokens, 20 pieces per length, lengths where an op differs: none, whole chunks that differ 0 of 2220 |
