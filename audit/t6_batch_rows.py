"""T6 batch rows: is a decode row computed the same with M = 1 as inside a batch of M = 2 to 8 rows?

a) per op: every Linear and RMSNorm of the model (9 per layer, final norm, lm_head). The
   inputs are real: 8 different requests at their first decode step. Row r of op(X[:M])
   is compared with op(x_r) for every M and r
b) end to end: one batched decode step for M requests (the row-wise parts batched, attention
   still per request with its own cache) vs M normal decode steps, comparing the logits

If every op is row invariant, batched decode becomes class V (exact, with a start-up check)
"""
import copy

import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from audit.common import add, compare, op_names, record_inputs, tally
from audit.t4_graphs import part_a, part_b
from reference.oracle import CHUNK, decode_one, new_cache, pick, prefill_chunk

M_MAX = 8


@torch.no_grad()
def prefilled(model, reqs, device):
    # cache and first token of each request after its prefill (oracle path)
    out = []
    for r in reqs:
        cache = new_cache(model)
        ids = torch.tensor(r["prompt_ids"], dtype=torch.long, device=device)
        for s in range(0, len(ids), CHUNK):
            row = prefill_chunk(model, cache, ids[s:s + CHUNK])
        out.append((cache, pick(row), len(ids)))
    return out



@torch.no_grad()
def batched_decode(model, caches, toks, pos, device):
    """One decode step for several requests: row-wise parts batched, attention per request"""
    m = model.model
    h = m.embed_tokens(torch.tensor(toks, device=device)[:, None])  # [M, 1, hidden]
    cos, sin = m.rotary_emb(h, torch.tensor(pos, device=device)[:, None])
    for i, layer in enumerate(m.layers):
        q, k, v = part_a(layer, h, cos, sin)
        outs = []
        for j, c in enumerate(caches):
            kk, vv = c.update(k[j:j + 1], v[j:j + 1], i)
            o, _ = sdpa_attention_forward(layer.self_attn, q[j:j + 1], kk, vv, None, dropout=0.0,
                                          scaling=layer.self_attn.scaling, sliding_window=layer.self_attn.sliding_window)
            outs.append(o.reshape(1, 1, -1))
        h = part_b(layer, h, torch.cat(outs).contiguous())
    return model.lm_head(m.norm(h))[:, -1]  # [M, vocab]


@torch.no_grad()
def run(model, reqs, device, args=None):
    pick8 = [r for r in reqs if not r["request_id"].startswith("x_rep")][:M_MAX]
    states = prefilled(model, pick8, device)
    mods = dict(model.named_modules())

    # a) per op, real inputs of 8 requests at their first decode step
    rec = [record_inputs(model, lambda c=c, t=t: decode_one(model, copy.deepcopy(c), t, device)) for c, t, _ in states]
    per_op, per_m = {}, {m: tally() for m in range(2, M_MAX + 1)}
    for name in op_names(model):
        op = mods[name]
        xs = torch.cat([r[name] for r in rec])  # [8, 1, d]
        single = [op(xs[j:j + 1]) for j in range(len(rec))]
        t = tally()
        for M in range(2, len(rec) + 1):
            out = op(xs[:M])
            for j in range(M):
                c = compare(out[j:j + 1], single[j])
                add(t, c, f"M={M} row {j}")
                add(per_m[M], c, name)
        per_op[name] = t
    bad_ops = sorted({n.split(".")[-1] for n, t in per_op.items() if t["unequal"]})

    # b) end to end logits of one batched decode step vs single steps
    # M = 1 only checks this hand written step itself: it must give the model's bits
    ref = [decode_one(model, copy.deepcopy(c), t, device) for c, t, _ in states]
    harness = tally()
    for j, (c, t, p) in enumerate(states):
        add(harness, compare(batched_decode(model, [copy.deepcopy(c)], [t], [p], device)[0], ref[j]), f"row {j}")
    e2e, flips = tally(), 0
    drift = {}
    for M in range(2, len(states) + 1):
        logits = batched_decode(model, [copy.deepcopy(c) for c, _, _ in states[:M]],
                                [t for _, t, _ in states[:M]], [p for _, _, p in states[:M]], device)
        for j in range(M):
            c = compare(logits[j], ref[j])
            add(e2e, c, f"M={M} row {j}")
            drift[M] = max(drift.get(M, 0.0), c["max_abs"] or 0.0)
            flips += pick(logits[j]) != pick(ref[j])
    ok = all(t["unequal"] == 0 for t in per_op.values()) and e2e["unequal"] == 0
    if harness["unequal"]:
        ok = None  #the step itself is off, so the end to end part says nothing
    return {"pass": ok, "requests": [r["request_id"] for r in pick8], "harness_m1": harness,
            "ops_with_differences": bad_ops,
            "per_m": per_m, "per_op": {n: t for n, t in per_op.items() if t["unequal"]},
            "ops_checked": len(per_op), "end_to_end": e2e, "end_to_end_flips": int(flips),
            "end_to_end_max_abs_by_m": drift,
            "summary": f"ops with row differences: {bad_ops or 'none'}; harness {harness['unequal']}/{harness['compared']}; end to end "
                       f"{e2e['unequal']}/{e2e['compared']} logits rows differ (max {e2e['max_abs']}), {int(flips)} flips"}
