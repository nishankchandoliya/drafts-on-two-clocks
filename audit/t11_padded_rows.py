"""T11 padded rows: does a chunk of c tokens keep its bits when the row-wise parts compute more rows?

A captured graph has a fixed number of rows. The last chunk of a prompt has c < 128 tokens, so it uses a
graph with R >= c rows where the first c rows are its tokens and nobody reads the rest. Every row is
computed on its own, so its bits change only when the library takes another kernel for R rows than for c

a) per op: one op of every shape in layer 0 and lm_head, on the inputs of a real 128-token chunk. For every
   c and R the first c rows of op(X[:R]) are compared with op(X[:c]). lm_head only needs its row c - 1
b) whole chunks: every length from 1 to 127 runs through the graphs with the rows that rows_for() in
   engine/executor.py gives it and through model(...), after 0 and after 256 tokens. The logits row and
   the KV of all layers have to be equal

It passes only if every length keeps its bits in both parts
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


@torch.no_grad()
def whole_chunks(model, ids, device, widths, pasts=(0, 256)):
    ex = GraphExecutor(model)
    sync = torch.cuda.synchronize if str(device).startswith("cuda") else lambda: None
    t, res = tally(), {}
    for R, lengths in widths.items():
        ex.build_chunk(R)
        ms, bad = {"model": [], "graph": []}, set()
        for past in pasts:
            start = new_cache(model)
            for s in range(0, past, CHUNK):
                prefill_chunk(model, start, ids[s:s + CHUNK])
            for c in [lengths[-1], *lengths]:  #the first one only warms up
                piece, caches, rows = ids[past:past + c], {}, {}
                for name, f in (("model", lambda k: prefill_chunk(model, k, piece)), ("graph", lambda k: ex.prefill_graph(k, piece, R))):
                    caches[name] = copy.deepcopy(start)
                    sync()
                    t0 = time.perf_counter()
                    rows[name] = f(caches[name])
                    sync()
                    ms[name].append((time.perf_counter() - t0) * 1000)
                same = compare(rows["model"], rows["graph"])["equal"]
                for a, b in zip(caches["model"].layers, caches["graph"].layers):
                    same = same and torch.equal(bits(a.keys), bits(b.keys)) and torch.equal(bits(a.values), bits(b.values))
                add(t, {"equal": same, "n_diff": 0, "max_abs": 0.0}, f"{c} tokens in {R} rows after {past}")
                if not same:
                    bad.add(c)
        res[R] = {"lengths": ranges(lengths), "differ": ranges(bad),
                  "wall_ms": {k: round(statistics.median(v), 2) for k, v in ms.items()}}
    return t, res


@torch.no_grad()
def run(model, reqs, device, args=None):
    ids = torch.tensor(max((r["prompt_ids"] for r in reqs), key=len), dtype=torch.long, device=device)  # needs 384 tokens
    x = record_inputs(model, lambda: prefill_chunk(model, new_cache(model), ids[:CHUNK]))
    layer = model.model.layers[0]
    good = {n: equal_rows(layer.get_submodule(n), x[f"model.layers.0.{n}"]) for n in OPS}
    good["lm_head"] = equal_rows(model.lm_head, x["lm_head"], last_row=True)
    all_ops = {c: [R for R in good["lm_head"][c] if all(R in g[c] for g in good.values())] for c in range(1, CHUNK + 1)}
    widths = {}
    for c in range(1, CHUNK):
        widths.setdefault(rows_for(c), []).append(c)
    t, res = whole_chunks(model, ids, device, widths)
    wrong = [c for c in range(1, CHUNK) if rows_for(c) not in all_ops[c]]
    return {"pass": t["unequal"] == 0 and not wrong, "per_op": {n: {c: ranges(v) for c, v in g.items()} for n, g in good.items()},
            "all_ops": {c: ranges(v) for c, v in all_ops.items()}, "graphs": res, "ops_differ": ranges(wrong), "whole_chunks": t,
            "summary": f"{len(res)} chunk graphs for 1 to 127 tokens, lengths where an op differs: {ranges(wrong) or 'none'}, "
                       f"whole chunks that differ {t['unequal']} of {t['compared']}"}
