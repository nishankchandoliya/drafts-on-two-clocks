"""T5 KV layout: attention over the cat-grown cache (what DynamicCache gives) vs over a
view into a preallocated [1, 2, 832, 128] buffer (what a preallocating KV manager would pass)

The real attention call is wrapped: after the normal call, the same call runs again with
K and V copied into the start of a preallocated buffer and passed as a view (other strides).
First chunks, later chunks and decodes are counted separately
"""
import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from audit.common import add, compare, tally
from reference.oracle import run_one

MAX_LEN = 832  #768 prompt + 64 outputs


@torch.no_grad()
def run(model, reqs, device, args=None):
    n = model.config.num_hidden_layers
    check = {0, n // 2, n - 1}  # three layers are enough to see a layout effect
    kinds = {"first_chunk": tally(), "later_chunk": tally(), "decode": tally()}
    strides = {}
    orig = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def att(module, q, k, v, mask, **kw):
        o, w = orig(module, q, k, v, mask, **kw)
        if module.layer_idx in check:
            T = k.shape[2]
            kb = torch.zeros(k.shape[0], k.shape[1], MAX_LEN, k.shape[3], dtype=k.dtype, device=k.device)
            vb = torch.zeros_like(kb)
            kb[:, :, :T].copy_(k)
            vb[:, :, :T].copy_(v)
            o2, _ = orig(module, q, kb[:, :, :T], vb[:, :, :T], mask, **kw)
            kind = "decode" if q.shape[2] == 1 else ("first_chunk" if mask is None else "later_chunk")
            add(kinds[kind], compare(o, o2), f"layer {module.layer_idx} q {q.shape[2]} kv {T}")
            strides.setdefault(kind, {"cache": list(k.stride()), "view": list(kb[:, :, :T].stride())})
        return o, w

    ALL_ATTENTION_FUNCTIONS["sdpa"] = att
    try:
        for r in reqs:
            run_one(model, r["prompt_ids"], r["output_tokens"], device)
    finally:
        ALL_ATTENTION_FUNCTIONS["sdpa"] = orig
    ok = all(t["unequal"] == 0 for t in kinds.values())
    return {"pass": ok, **kinds, "strides": strides,
            "summary": ", ".join(f"{k}: {t['unequal']}/{t['compared']} differ" for k, t in kinds.items())}
