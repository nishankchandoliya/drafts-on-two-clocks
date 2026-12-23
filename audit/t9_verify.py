"""T9 multi-token verify: one forward over k + 1 tokens vs k + 1 one-token forwards, k = 1 to 7

this is what speculative decoding does: a draft proposes k tokens and the target checks
them all in one forward. Here the k + 1 tokens are the oracle's own next tokens, so we
compare the logits rows the verify forward gives with the rows of normal decode steps
"""
import copy

import torch

from audit.common import add, compare, tally
from audit.t6_batch_rows import prefilled
from reference.oracle import decode_one, pick

K_MAX = 7
USE = {"b0", "b1", "s0", "p0", "x_len1", "x_len300"}


@torch.no_grad()
def run(model, reqs, device, args=None):
    sel = [r for r in reqs if r["request_id"] in USE] or reqs[:4]
    by_k = {k: tally() for k in range(1, K_MAX + 1)}
    flips = {k: 0 for k in by_k}
    for (cache, t0, _), r in zip(prefilled(model, sel, device), sel):
        c = copy.deepcopy(cache)
        toks, rows = [t0], []
        for _ in range(K_MAX + 1):  #normal decode steps
            rows.append(decode_one(model, c, toks[-1], device))
            toks.append(pick(rows[-1]))
        for k in by_k:
            c = copy.deepcopy(cache)
            ids = torch.tensor([toks[:k + 1]], device=device)
            out = model(input_ids=ids, past_key_values=c, use_cache=True).logits[0]  # [k + 1, vocab]
            for j in range(k + 1):
                add(by_k[k], compare(out[j], rows[j]), f"{r['request_id']} row {j}")
                flips[k] += pick(out[j]) != pick(rows[j])
    ok = all(t["unequal"] == 0 for t in by_k.values())
    return {"pass": ok, "requests": [r["request_id"] for r in sel], "by_k": by_k,
            "flips": {k: int(v) for k, v in flips.items()},
            "summary": "rows differ: " + ", ".join(f"k={k}: {t['unequal']}/{t['compared']}" for k, t in by_k.items())}
