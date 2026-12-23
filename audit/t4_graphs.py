"""T4 graphs: CUDA graph replay vs eager for the two graph-safe parts of a layer

part A: input norm, q/k/v projections and rotary (before the cache update)
part B: o_proj, residual, post norm, MLP, residual
Attention itself stays eager becuase its shape grows with the cache.

Inputs are real: hooks record each layer's input, cos/sin, the attention output and
the layer output during real decode steps. Two checks:
- split vs model: our eager part A and part B give exactly what the model computed
- graph vs eager: one captured graph per layer and part, replayed on every sample
"""
import torch
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from audit.common import add, compare, tally
from reference.oracle import run_one

N_SAMPLES = 6  # decode steps recorded per run


def part_a(layer, h, cos, sin):
    x = layer.input_layernorm(h)
    att = layer.self_attn
    shape = (*h.shape[:-1], -1, att.head_dim)
    q = att.q_proj(x).view(shape).transpose(1, 2)
    k = att.k_proj(x).view(shape).transpose(1, 2)
    v = att.v_proj(x).view(shape).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    return q, k, v


def part_b(layer, h, attn):
    # attn: attention output before o_proj, shape [1, 1, hidden]
    h = h + layer.self_attn.o_proj(attn)
    return h + layer.mlp(layer.post_attention_layernorm(h))


@torch.no_grad()
def record(model, reqs, device, want=N_SAMPLES):
    """Run the oracle with hooks on. Returns samples: for each decode step a list of
    per layer dicts with h, cos, sin, q, k, v, attn, out"""
    layers = model.model.layers
    samples, cur = [], {}
    orig = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def pre(mod, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        if h.shape[1] == 1:
            cos, sin = kwargs["position_embeddings"]
            cur[mod.self_attn.layer_idx] = {"h": h.clone(), "cos": cos.clone(), "sin": sin.clone()}

    def post(mod, args, kwargs, out):
        i = mod.self_attn.layer_idx
        if i in cur:
            cur[i]["out"] = out.clone()
            if i == len(layers) - 1:
                samples.append([cur[j] for j in range(len(layers))])
                cur.clear()

    def att(module, q, k, v, mask, **kw):
        o, w = orig(module, q, k, v, mask, **kw)
        if q.shape[2] == 1:
            cur[module.layer_idx].update(q=q.clone(), k=k[:, :, -1:].clone(), v=v[:, :, -1:].clone(),
                                         attn=o.reshape(1, 1, -1).contiguous().clone())
        return o, w

    hs = [l.register_forward_pre_hook(pre, with_kwargs=True) for l in layers]
    hs += [l.register_forward_hook(post, with_kwargs=True) for l in layers]
    ALL_ATTENTION_FUNCTIONS["sdpa"] = att
    try:
        for r in reqs:
            if len(samples) >= want:
                break
            run_one(model, r["prompt_ids"], min(r["output_tokens"], 3), device)
    finally:
        for h in hs:
            h.remove()
        ALL_ATTENTION_FUNCTIONS["sdpa"] = orig
    return samples[:want]


def capture(fn, args):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):  # warm up outside the graph
        for _ in range(3):
            fn(*args)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn(*args)
    return g, out


@torch.no_grad()
def run(model, reqs, device, args=None):
    pick = [r for r in reqs if r["output_tokens"] >= 2][:N_SAMPLES]
    samples = record(model, pick, device)
    layers = model.model.layers
    split_a, split_b = tally(), tally()
    for si, smp in enumerate(samples):
        for i, d in enumerate(smp):
            q, k, v = part_a(layers[i], d["h"], d["cos"], d["sin"])
            for name, x in (("q", q), ("k", k), ("v", v)):
                add(split_a, compare(x, d[name]), f"sample {si} layer {i} {name}")
            add(split_b, compare(part_b(layers[i], d["h"], d["attn"]), d["out"]), f"sample {si} layer {i}")
    res = {"samples": len(samples), "layers": len(layers), "split_vs_model_part_a": split_a,
           "split_vs_model_part_b": split_b}
    ok = split_a["unequal"] == 0 and split_b["unequal"] == 0

    if not str(device).startswith("cuda"):
        res.update(graphs="skipped, needs cuda", summary="split checked only (no cuda)", **{"pass": None if ok else False})
        return res

    ga, gb = tally(), tally()
    d0 = samples[0]
    for i, layer in enumerate(layers):
        sh, scos, ssin, sattn = (d0[i][k].clone() for k in ("h", "cos", "sin", "attn"))
        g1, outa = capture(lambda: part_a(layer, sh, scos, ssin), ())
        g2, outb = capture(lambda: part_b(layer, sh, sattn), ())
        for si, smp in enumerate(samples):
            d = smp[i]
            sh.copy_(d["h"]); scos.copy_(d["cos"]); ssin.copy_(d["sin"]); sattn.copy_(d["attn"])
            g1.replay()
            g2.replay()
            ea = part_a(layer, d["h"], d["cos"], d["sin"])
            for x, y, n in zip(outa, ea, "qkv"):
                add(ga, compare(x, y), f"sample {si} layer {i} {n}")
            add(gb, compare(outb, part_b(layer, d["h"], d["attn"])), f"sample {si} layer {i}")
        del g1, g2
    res.update(graph_vs_eager_part_a=ga, graph_vs_eager_part_b=gb)
    ok = ok and ga["unequal"] == 0 and gb["unequal"] == 0
    res["pass"] = ok
    res["summary"] = (f"split vs model: {split_a['unequal'] + split_b['unequal']} differ; graph vs eager: "
                      f"part A {ga['unequal']}/{ga['compared']}, part B {gb['unequal']}/{gb['compared']} differ")
    return res
