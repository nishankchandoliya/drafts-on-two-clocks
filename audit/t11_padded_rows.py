"""T11 padded rows: does a chunk of c tokens keep its bits when the row-wise parts compute more rows?

A captured graph has a fixed number of rows. The last chunk of a prompt has c < 128 tokens, so it uses a
graph with R >= c rows where the first c rows are its tokens and nobody reads the rest. Every row is
computed on its own, so its bits change only when the library takes another kernel for R rows than for c

a) per op: one op of every shape in layer 0 and lm_head, on the inputs of a real 128-token chunk. For every
   c and R the first c rows of op(X[:R]) are compared with op(X[:c]). lm_head only needs its row c - 1.
   The mean inside the RMSNorm is compared before the norm rounds to fp16, because a sum in another order
   changes the last bit of a float and the rounding hides it most of the time
b) whole chunks: every length that has graphs in the engine runs through them with the rows that rows_for() in
   engine/executor.py gives it and through model(...), with 20 different pieces of the prompts. The logits
   row and the KV of all layers have to be equal

It passes only if every length with graphs keeps its bits in both parts
"""
import copy
import statistics
import time

import torch

from audit.common import INT_OF, add, compare, record_inputs, tally
from engine.executor import GraphExecutor, rows_for
from reference.oracle import CHUNK, new_cache, prefill_chunk

OPS = ["input_layernorm", "self_attn.q_proj", "self_attn.k_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj"]


def bits(t):
    return t.contiguous().view(INT_OF[t.element_size()])

def ranges(xs):
    # [3, 4, 5, 9] -> "3-5, 9"
    out = []
    for x in sorted(xs):
        if out and x == out[-1][1] + 1:
            out[-1][1] = x
        else:
            out.append([x, x])
    return ", ".join(f"{a}-{b}" if b > a else str(a) for a, b in out)


@torch.no_grad()
def equal_rows(op, x, last_row=False):
    """{c: the R >= c whose first c rows have the bits of a run with c rows}"""
    n = x.shape[1]
    cut = lambda y, c: y[c - 1:c] if last_row else y[:c]
    own = {c: cut(bits(op(x[:, :c])[0]), c) for c in range(1, n + 1)}
    good = {c: [] for c in own}
    for R in range(1, n + 1):
        y = bits(op(x[:, :R])[0])
        for c, differs in enumerate(torch.stack([(cut(y, c) != own[c]).any() for c in range(1, R + 1)]).tolist(), 1):
            if not differs:
                good[c].append(R)
    return good


def pieces(reqs, n):
    # n places (prompt, tokens before the chunk) with a full chunk after them, spread over all prompts
    places = [(r["prompt_ids"], past) for r in reqs for past in range(0, len(r["prompt_ids"]) - CHUNK + 1, CHUNK)]
    step = max(1, len(places) / n)
    return [places[int(i * step)] for i in range(min(n, len(places)))]


@torch.no_grad()
def whole_chunks(model, places, device, widths):
    ex = GraphExecutor(model)
    sync = torch.cuda.synchronize if str(device).startswith("cuda") else lambda: None
    t, bad = tally(), {R: {} for R in widths}
    ms = {R: {"model": [], "graph": []} for R in widths}
    for R in widths:
        ex.build_chunk(R)
    for prompt, past in places:
        ids, start = torch.tensor(prompt, dtype=torch.long, device=device), new_cache(model)
        for s in range(0, past, CHUNK):
            prefill_chunk(model, start, ids[s:s + CHUNK])
        for R, lengths in widths.items():
            for c in lengths:
                piece, caches, rows = ids[past:past + c], {}, {}
                for name, f in (("model", lambda k: prefill_chunk(model, k, piece)), ("graph", lambda k: ex.prefill_graph(k, piece, R))):
                    caches[name] = copy.deepcopy(start)
                    sync()
                    t0 = time.perf_counter()
                    rows[name] = f(caches[name])
                    sync()
                    ms[R][name].append((time.perf_counter() - t0) * 1000)
                same = compare(rows["model"], rows["graph"])["equal"]
                for a, b in zip(caches["model"].layers, caches["graph"].layers):
                    same = same and torch.equal(bits(a.keys), bits(b.keys)) and torch.equal(bits(a.values), bits(b.values))
                add(t, {"equal": same, "n_diff": 0, "max_abs": 0.0}, f"{c} tokens in {R} rows after {past}")
                if not same:
                    bad[R][c] = bad[R].get(c, 0) + 1
    # differ_count: in how many of the pieces every wrong length had other bits
    return t, {R: {"lengths": ranges(lengths), "differ": ranges(bad[R]), "differ_count": bad[R],
                   "wall_ms": {k: round(statistics.median(v), 2) for k, v in ms[R].items()}} for R, lengths in widths.items()}


@torch.no_grad()
def run(model, reqs, device, args=None, samples=20):
    ids = torch.tensor(max((r["prompt_ids"] for r in reqs), key=len), dtype=torch.long, device=device)
    x = record_inputs(model, lambda: prefill_chunk(model, new_cache(model), ids[:CHUNK]))
    layer = model.model.layers[0]
    good = {n: equal_rows(layer.get_submodule(n), x[f"model.layers.0.{n}"]) for n in OPS}
    good["mean in the norm"] = equal_rows(lambda h: h.float().pow(2).mean(-1, keepdim=True), x["model.layers.0.input_layernorm"])
    good["lm_head"] = equal_rows(model.lm_head, x["lm_head"], last_row=True)
    all_ops = {c: [R for R in good["lm_head"][c] if all(R in g[c] for g in good.values())] for c in range(1, CHUNK + 1)}
    widths = {}
    lengths = [c for c in range(1, CHUNK) if rows_for(c)]
    for c in lengths:
        widths.setdefault(rows_for(c), []).append(c)
    places = pieces(reqs, samples)
    t, res = whole_chunks(model, places, device, widths)
    wrong = [c for c in lengths if rows_for(c) not in all_ops[c]]
    where = ", ".join(f"{g['differ']} tokens in {R} rows" for R, g in res.items() if g["differ"])
    return {"pass": t["unequal"] == 0 and not wrong, "per_op": {n: {c: ranges(v) for c, v in g.items()} for n, g in good.items()},
            "all_ops": {c: ranges(v) for c, v in all_ops.items()}, "graphs": res, "ops_differ": ranges(wrong), "whole_chunks": t,
            "summary": f"{len(res)} chunk graphs for {ranges(lengths)} tokens, {len(places)} pieces per length, lengths where an op differs: {ranges(wrong) or 'none'}, "
                       f"whole chunks that differ {t['unequal']} of {t['compared']}" + (f" ({where})" if where else "")}
