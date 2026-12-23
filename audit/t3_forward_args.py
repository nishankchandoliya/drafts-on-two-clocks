"""T3 forward arguments: does an explicit attention mask, position ids or cache
positions change any logits bit? (we dont know the organisers exact call)

All variants run side by side with their own caches and always get the same input
token (the default's argmax), so every forward is compared on the same input.
Every logits row of every forward is compared, not only the last one

Info only (C4): the math SDPA kernel instead of the default one, and
allow_fp16_reduced_precision_reduction turned off. Also lists the CUDA kernels
that one first chunk, one later chunk and one decode run on the GPU
"""
import contextlib

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from audit.common import add, compare, tally
from reference.oracle import CHUNK, new_cache, pick

PICK = {"b0", "b1", "b3", "s0", "p0"}  # public prompts of every length, plus all synthetic ones


def ones_mask(p, L, dev):
    return {"attention_mask": torch.ones(1, p + L, dtype=torch.long, device=dev)}


def pos_ids(p, L, dev):
    return {"position_ids": torch.arange(p, p + L, device=dev)[None]}


def cache_pos(p, L, dev):
    return {"cache_position": torch.arange(p, p + L, device=dev)}


@contextlib.contextmanager
def fp16_reduction_off():
    old = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = old


# name -> (extra forward kwargs, context manager)
VARIANTS = {
    "attention_mask": (ones_mask, None),
    "position_ids": (pos_ids, None),
    "cache_position": (cache_pos, None),
    "all_three": (lambda p, L, d: {**ones_mask(p, L, d), **pos_ids(p, L, d), **cache_pos(p, L, d)}, None),
}
INFO = {
    "sdpa_math_kernel": (None, lambda: sdpa_kernel([SDPBackend.MATH])),
    "fp16_reduction_off": (None, fp16_reduction_off),
}


@torch.no_grad()
def fwd(model, cache, ids, p, device, how=(None, None)):
    kw = how[0](p, len(ids), device) if how[0] else {}
    ctx = how[1]() if how[1] else contextlib.nullcontext()
    with ctx:
        return model(input_ids=ids[None], past_key_values=cache, use_cache=True, **kw).logits[0]


def lockstep(model, reqs, device):
    names = {**VARIANTS, **INFO}
    res = {k: {"tally": tally(), "flips": 0, "error": None} for k in names}
    for r in reqs:
        rid = r["request_id"]
        caches = {k: new_cache(model) for k in ["default", *names]}
        ids = torch.tensor(r["prompt_ids"], dtype=torch.long, device=device)
        todo = [ids[s:s + CHUNK] for s in range(0, len(ids), CHUNK)]
        p, n_tok = 0, 0
        while todo:
            x = todo.pop(0)
            decides = not todo  # final chunk or a decode: its last row picks a token
            base = fwd(model, caches["default"], x, p, device)
            for k, how in names.items():
                if res[k]["error"]:
                    continue
                try:
                    out = fwd(model, caches[k], x, p, device, how)
                except Exception as e:  # a variant the model does not accept
                    res[k]["error"] = f"{type(e).__name__}: {e}"[:300]
                    continue
                add(res[k]["tally"], compare(base, out), f"{rid} pos {p}")
                if decides and pick(base[-1]) != pick(out[-1]):
                    res[k]["flips"] += 1
            p += len(x)
            if decides:
                n_tok += 1
                if n_tok < r["output_tokens"]:
                    todo.append(torch.tensor([pick(base[-1])], device=device))  #same input for every variant
    return res


def kernels(model, device):
    # cuda kernel names of a first chunk, a later chunk and a decode (which sdpa kernel runs)
    from torch.profiler import ProfilerActivity, profile
    ids = torch.arange(1000, 1300, device=device)
    cache = new_cache(model)
    out = {}
    for name, x in [("first_chunk", ids[:128]), ("later_chunk", ids[128:256]), ("later_chunk_44", ids[256:]),
                    ("decode", ids[:1])]:
        p = cache.get_seq_length()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fwd(model, cache, x, p, device)
            torch.cuda.synchronize()
        names = sorted({e.name for e in prof.events() if str(e.device_type).endswith("CUDA")})
        att = [n for n in names if any(w in n.lower() for w in ("fmha", "attention", "flash", "softmax", "cudnn", "efficient"))]
        out[name] = {"attention_kernels": att, "n_kernel_names": len(names), "all": names}
    return out


def run(model, reqs, device, args=None):
    small = [r for r in reqs if r["request_id"] in PICK or r["request_id"].startswith("x_")]
    res = lockstep(model, small, device)
    main = {k: res[k] for k in VARIANTS}
    ok = all(v["error"] is None and v["tally"]["unequal"] == 0 for v in main.values())
    out = {"pass": ok, "requests": [r["request_id"] for r in small], "variants": main,
           "info": {k: res[k] for k in INFO}}
    if str(device).startswith("cuda"):
        out["kernels"] = kernels(model, device)
    bad = [k for k, v in main.items() if v["error"] or v["tally"]["unequal"]]
    info = ", ".join(f"{k}: {v['tally']['unequal']}/{v['tally']['compared']} differ" for k, v in res.items() if k in INFO)
    out["summary"] = (f"variants with differences: {bad or 'none'}; {info}")
    return out
