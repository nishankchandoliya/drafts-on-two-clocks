"""T8 chunk size: prefill with 16, 32, 64, 256, 512 or 768-token chunks vs the oracle's 128

Bits: the first-token logits, the KV cache after the prompt and the logits of 8 decode
steps that follow (fed with the oracle's tokens, so only the cache is diffrent).
Time (change C2): how long one chunk and a whole 768-token prompt take for each size,
body only (logits for the last row) and with lm_head on all rows (a plain call)
"""
import statistics
import time

import torch

from audit.common import add, compare, tally
from reference.oracle import decode_one, new_cache, pick

SIZES = [16, 32, 64, 128, 256, 512, 768]
N_DECODE = 8


@torch.no_grad()
def prefill(model, ids, size, last_row_only=False):
    cache = new_cache(model)
    for s in range(0, len(ids), size):
        out = model(input_ids=ids[None, s:s + size], past_key_values=cache, use_cache=True,
                    logits_to_keep=1 if last_row_only else 0)
    return cache, out.logits[0, -1]


@torch.no_grad()
def follow(model, cache, toks, device):
    # decode rows after the prompt, always fed with the same tokens
    return [decode_one(model, cache, t, device) for t in toks]


def timing(model, ids, device, repeat=5):
    if not str(device).startswith("cuda"):
        return "skipped, needs cuda"
    res = {}
    for size in SIZES:
        row = {}
        for mode, last in (("body", True), ("plain", False)):
            prefill(model, ids, size, last)  # warmup
            ts = []
            for _ in range(repeat):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                prefill(model, ids, size, last)
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000)
            n_chunks = -(-len(ids) // size)
            row[mode] = {"total_ms": round(statistics.median(ts), 2), "min_ms": round(min(ts), 2),
                         "per_chunk_ms": round(statistics.median(ts) / n_chunks, 2), "chunks": n_chunks}
        res[size] = row
    return res



@torch.no_grad()
def run(model, reqs, device, args=None):
    use = {"b1", "b3", "p0", "p1"}  # public prompts of 256, 512 and 768 tokens, plus the long synthetic ones
    longs = [r for r in reqs if len(r["prompt_ids"]) > 128 and (r["request_id"] in use or r["request_id"].startswith("x_"))]
    longs = longs or [r for r in reqs if len(r["prompt_ids"]) > 128]
    first = {s: tally() for s in SIZES if s != 128}
    kv = {s: tally() for s in first}
    later = {s: tally() for s in first}
    flips = {s: 0 for s in first}
    for r in longs:
        ids = torch.tensor(r["prompt_ids"], dtype=torch.long, device=device)
        c0, row0 = prefill(model, ids, 128)
        kv0 = [(l.keys.clone(), l.values.clone()) for l in c0.layers]  #before any decode
        toks, rows0 = [pick(row0)], []
        for _ in range(N_DECODE):  # oracle rows and tokens of the next steps
            rows0.append(decode_one(model, c0, toks[-1], device))
            toks.append(pick(rows0[-1]))
        for s in first:
            c, row = prefill(model, ids, s)
            add(first[s], compare(row, row0), r["request_id"])
            flips[s] += pick(row) != pick(row0)
            for i, (la, (k0, v0)) in enumerate(zip(c.layers, kv0)):
                add(kv[s], compare(la.keys, k0), f"{r['request_id']} layer {i} keys")
                add(kv[s], compare(la.values, v0), f"{r['request_id']} layer {i} values")
            for j, (a, b) in enumerate(zip(follow(model, c, toks[:N_DECODE], device), rows0)):
                add(later[s], compare(a, b), f"{r['request_id']} step {j + 1}")
                flips[s] += pick(a) != pick(b)
    x = next((r for r in reqs if len(r["prompt_ids"]) == 768), longs[-1])
    t = timing(model, torch.tensor(x["prompt_ids"], dtype=torch.long, device=device), device)
    ok = all(first[s]["unequal"] == 0 and kv[s]["unequal"] == 0 for s in first)
    return {"pass": ok, "requests": [r["request_id"] for r in longs],
            "first_token_logits": first, "kv_cache": kv, "decode_logits_after": later,
            "flips": {s: int(v) for s, v in flips.items()}, "timing_prompt": x["request_id"], "timing": t,
            "summary": "first-token rows differ: " + ", ".join(f"{s}: {first[s]['unequal']}/{first[s]['compared']}" for s in first)}
