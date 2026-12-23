"""T7 mixed rows: a prefill chunk and n decode rows in one pass (128 + n rows)

a) per op: for every Linear and RMSNorm, with real inputs (one 128-token chunk and the
   decode rows of 8 other requests), are the n decode rows the same as each row alone
   and are the 128 chunk rows the same as the chunk alone?
b) end to end: one hand written step that runs the chunk and n decodes through the
   row-wise parts together (attention stays per request, with the mask the model used)
   vs the normal chunk call and n normal decode calls
Both must hold for a mixed prefill + decode step to be exact
"""
import copy

import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from audit.common import add, compare, op_names, record_inputs, tally
from audit.t4_graphs import part_a, part_b
from audit.t6_batch_rows import prefilled
from reference.oracle import CHUNK, decode_one, new_cache, pick, prefill_chunk


@torch.no_grad()
def chunk_masks(model, cache, ids):
    """Run a chunk normally and keep the attention mask each layer got"""
    masks, orig = {}, ALL_ATTENTION_FUNCTIONS["sdpa"]

    def att(module, q, k, v, mask, **kw):
        masks[module.layer_idx] = mask
        return orig(module, q, k, v, mask, **kw)
    ALL_ATTENTION_FUNCTIONS["sdpa"] = att
    try:
        logits = model(input_ids=ids[None], past_key_values=cache, use_cache=True).logits[0]
    finally:
        ALL_ATTENTION_FUNCTIONS["sdpa"] = orig
    return logits, masks


@torch.no_grad()
def mixed_step(model, chunk, decs, device):
    """chunk: (cache, ids, start position, masks) or None. decs: list of (cache, token, position).
    Returns logits [rows, vocab], chunk rows first"""
    m = model.model
    ids, pos = [], []
    if chunk:
        ids += chunk[1].tolist()
        pos += list(range(chunk[2], chunk[2] + len(chunk[1])))
    ids += [t for _, t, _ in decs]
    pos += [p for _, _, p in decs]
    h = m.embed_tokens(torch.tensor([ids], device=device))  # one sequence of all rows [1, rows, hidden]
    cos, sin = m.rotary_emb(h, torch.tensor([pos], device=device))
    nc = len(chunk[1]) if chunk else 0
    for i, layer in enumerate(m.layers):
        att = layer.self_attn
        q, k, v = part_a(layer, h, cos, sin)
        outs = []
        parts = ([(chunk[0], 0, nc, chunk[3][i])] if chunk else []) + [(c, nc + j, nc + j + 1, None) for j, (c, _, _) in enumerate(decs)]
        for cache, a, b, mask in parts:
            kk, vv = cache.update(k[:, :, a:b], v[:, :, a:b], i)
            o, _ = sdpa_attention_forward(att, q[:, :, a:b], kk, vv, mask, dropout=0.0,
                                          scaling=att.scaling, sliding_window=att.sliding_window)
            outs.append(o.reshape(1, b - a, -1))
        h = part_b(layer, h, torch.cat(outs, dim=1).contiguous())
    return model.lm_head(m.norm(h))[0]



@torch.no_grad()
def run(model, reqs, device, args=None):
    #the chunk: second chunk of the first prompt that has one (a chunk with a cache behind it)
    long = next(r for r in reqs if len(r["prompt_ids"]) >= 2 * CHUNK)
    ids = torch.tensor(long["prompt_ids"], dtype=torch.long, device=device)
    base = new_cache(model)
    prefill_chunk(model, base, ids[:CHUNK])
    piece = ids[CHUNK:2 * CHUNK]
    chunk_in = record_inputs(model, lambda: prefill_chunk(model, copy.deepcopy(base), piece))
    ref_chunk, masks = chunk_masks(model, copy.deepcopy(base), piece)

    others = [r for r in reqs if r["request_id"] != long["request_id"] and not r["request_id"].startswith("x_rep")][:8]
    states = prefilled(model, others, device)
    dec_in = [record_inputs(model, lambda c=c, t=t: decode_one(model, copy.deepcopy(c), t, device)) for c, t, _ in states]
    ref_dec = [decode_one(model, copy.deepcopy(c), t, device) for c, t, _ in states]

    # a) per op
    mods = dict(model.named_modules())
    dec_t, chunk_t = tally(), tally()
    by_n = {n: tally() for n in range(1, len(dec_in) + 1)}
    bad = set()
    for name in op_names(model):
        op = mods[name]
        ch = chunk_in[name]                      # [1, 128, d]
        d = torch.cat([x[name] for x in dec_in], dim=1)  # [1, 8, d]
        ch_alone = op(ch)
        singles = [op(d[:, j:j + 1]) for j in range(d.shape[1])]
        for n in range(1, d.shape[1] + 1):
            out = op(torch.cat([ch, d[:, :n]], dim=1))   # [1, 128 + n, *]
            c = compare(out[:, :CHUNK], ch_alone)
            add(chunk_t, c, f"{name} n={n}")
            ok = c["equal"]
            for j in range(n):
                c = compare(out[:, CHUNK + j:CHUNK + j + 1], singles[j])
                add(dec_t, c, f"{name} n={n} row {j}")
                add(by_n[n], c, name)
                ok = ok and c["equal"]
            if not ok:
                bad.add(name.split(".")[-1])

    # b) end to end. first the step on its own parts: chunk alone and each decode alone
    chunk = lambda: (copy.deepcopy(base), piece, CHUNK, masks)
    harness = tally()
    add(harness, compare(mixed_step(model, chunk(), [], device), ref_chunk), "chunk alone")
    for j, (c, t, p) in enumerate(states):
        add(harness, compare(mixed_step(model, None, [(copy.deepcopy(c), t, p)], device)[0], ref_dec[j]), f"decode {j} alone")
    e2e_chunk, e2e_dec, flips = tally(), tally(), 0
    for n in range(1, len(states) + 1):
        out = mixed_step(model, chunk(), [(copy.deepcopy(c), t, p) for c, t, p in states[:n]], device)
        add(e2e_chunk, compare(out[:CHUNK], ref_chunk), f"n={n}")
        flips += pick(out[CHUNK - 1]) != pick(ref_chunk[-1])
        for j in range(n):
            add(e2e_dec, compare(out[CHUNK + j], ref_dec[j]), f"n={n} row {j}")
            flips += pick(out[CHUNK + j]) != pick(ref_dec[j])

    ok = dec_t["unequal"] == 0 and chunk_t["unequal"] == 0 and e2e_chunk["unequal"] == 0 and e2e_dec["unequal"] == 0
    if harness["unequal"]:
        ok = None
    return {"pass": ok, "chunk_from": long["request_id"], "decodes_from": [r["request_id"] for r in others],
            "ops_with_differences": sorted(bad),
            "decode_rows": dec_t, "chunk_rows": chunk_t, "decode_rows_by_n": by_n,
            "harness": harness, "end_to_end_chunk": e2e_chunk, "end_to_end_decode": e2e_dec, "end_to_end_flips": int(flips),
            "summary": f"per op: decode rows {dec_t['unequal']}/{dec_t['compared']} differ, chunk rows "
                       f"{chunk_t['unequal']}/{chunk_t['compared']}; harness {harness['unequal']}/{harness['compared']}; end to end: "
                       f"chunk {e2e_chunk['unequal']}/{e2e_chunk['compared']}, decode {e2e_dec['unequal']}/{e2e_dec['compared']} "
                       f"(max {max(e2e_chunk['max_abs'], e2e_dec['max_abs'])}), {int(flips)} flips"}
