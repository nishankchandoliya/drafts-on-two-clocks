"""T10 margins: how far the oracle's top token is ahead of the second one, at every row that picks a token

A logits drift of d (in the other tests) can only flip a token where the margin is at
most 2d, so these margins turn the drifts of T2 and T6 to T9 into a flip risk.
Margins are stored as raw values and as fp16 steps (ULP) for the figure
"""
import torch

from audit.common import ulp_gap
from reference.oracle import pick, run_one


@torch.no_grad()
def run(model, reqs, device, args=None):
    rows = []  # [request, step, margin, margin in fp16 steps, top1 logit, top1 id, top2 id]
    for r in reqs:
        step = [0]

        def on_row(row, rid=r["request_id"]):
            v, i = torch.topk(row, 2)
            #topk keeps equal values too, so a tie gives margin 0
            top1 = pick(row)  # on a tie topk may list the higher id first, the oracle takes the lower one
            top2 = int(i[1]) if int(i[0]) == top1 else int(i[0])
            rows.append([rid, step[0], float(v[0]) - float(v[1]), ulp_gap(v[0], v[1]), float(v[0]), top1, top2])
            step[0] += 1
        run_one(model, r["prompt_ids"], r["output_tokens"], device, on_row=on_row)

    m = sorted(x[2] for x in rows)
    u = sorted(x[3] for x in rows)
    q = lambda xs, f: xs[min(len(xs) - 1, int(f * len(xs)))]
    small = {f"le_{k}_ulp": sum(1 for x in u if x <= k) for k in (0, 1, 2, 4, 8, 16)}
    return {"pass": None, "rows": len(rows), "min_margin": m[0], "median_margin": q(m, 0.5),
            "min_ulp": u[0], "median_ulp": q(u, 0.5), "small_margins": small,
            "fields": ["request", "step", "margin", "margin_ulp", "top1_logit", "top1_id", "top2_id"],
            "margins": rows,
            "summary": f"{len(rows)} rows, smallest margin {m[0]:.6g} ({u[0]} fp16 steps), "
                       f"median {q(m, 0.5):.4g}; rows within 2 steps: {small['le_2_ulp']}"}
