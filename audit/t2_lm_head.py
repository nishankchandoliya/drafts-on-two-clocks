"""T2 lm_head shape: logits of the last chunk position with lm_head on all chunk rows
(what a plain model call does) vs on the last row only (logits_to_keep=1)

Both use the oracle's own prefill_chunk on two caches that run side by side. This
decides how first tokens (and stored block logits) may be computed
"""
from audit.common import add, compare, tally
from reference.oracle import CHUNK, new_cache, pick, prefill_chunk

import torch


def run(model, reqs, device, args=None):
    every, final, kv = tally(), tally(), tally()
    flips = []
    for r in reqs:
        ids = torch.tensor(r["prompt_ids"], dtype=torch.long, device=device)
        ca, cb = new_cache(model), new_cache(model)
        n = len(r["prompt_ids"])
        for s in range(0, n, CHUNK):
            a = prefill_chunk(model, ca, ids[s:s + CHUNK], last_row_only=False)
            b = prefill_chunk(model, cb, ids[s:s + CHUNK], last_row_only=True)
            c = compare(a, b)
            add(every, c, f"{r['request_id']} chunk {s // CHUNK}")
            if s + CHUNK >= n:  #final chunk: this row gives the first token
                add(final, c, r["request_id"])
                if pick(a) != pick(b):
                    flips.append(r["request_id"])
        for i, (la, lb) in enumerate(zip(ca.layers, cb.layers)):  # the lm_head must not touch the cache
            add(kv, compare(la.keys, lb.keys), f"{r['request_id']} layer {i} keys")
            add(kv, compare(la.values, lb.values), f"{r['request_id']} layer {i} values")
    ok = every["unequal"] == 0
    return {"pass": ok, "all_chunks": every, "final_chunks": final, "first_token_flips": flips, "kv_cache": kv,
            "summary": f"{every['unequal']}/{every['compared']} chunk rows differ, max abs {every['max_abs']}, "
                       f"{len(flips)} first-token flips"}
