"""Lean decode vs model(...): every logits row and the whole KV cache, bit for bit

  python audit/lean_bitwise.py                 # T4, writes results/lean_bitwise_<place>.json
  python audit/lean_bitwise.py --graphs        # the same with CUDA graphs, results/graph_bitwise_<place>.json
  python audit/lean_bitwise.py --chunks        # prefill chunks as CUDA graphs, results/chunk_bitwise_<place>.json
  python audit/lean_bitwise.py --device cpu --dtype float32 --quick --steps 4   # dry run

Each prompt (the public ones without exact repeats plus the synthetic ones from
audit/common.py) is prefilled once through the model with 128-token chunks. The cache
is copied and both paths then decode the same tokens in lockstep: the oracle's
decode_one on one copy and the lean forward on the other. The next token is the
argmax of the model row. Decoding goes on past the requested output length, so 29
prompts x 70 steps give 2,030 decode steps at KV lengths from 2 to 838

it passes only with zero differing bits in every logits row, every token and both
caches at the end of every prompt. It also checks the cos/sin table against the
rotary module one position at a time and times both paths per step

With --graphs the second path is engine/executor.py (the lean forward replayed as CUDA
graphs). If a row differs, the step is done again eagerly from the same cache and
compared with the graph buffers layer by layer, so the result file names the first
part that differs

--chunks tests the graph prefill of engine/executor.py. Every chunk of the prompts runs through model(...)
on one cache and through the graphs on another one. All 128 logits rows of a full chunk, the last row of a
shorter one and the keys and values of every layer must have the same bits. 20 more random prompts of 768
tokens give every past length from 0 to 640 often enough and 40 of random length give the short chunks. After each
prompt a few decode steps follow on both caches, with the graph decode on the second one, because
all graphs share one memory pool
"""
import argparse
import copy
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen2.modeling_qwen2 import eager_attention_forward

from audit.common import add, add_args, compare, env_record, load_model, prompts, tally
from bench.env_check import where
from bench.run_practice import git_commit, gpu_state
from engine.executor import GraphExecutor, chunk_mask, rows_for
from engine.lean import Lean, hf_attention, part_a, part_b
from reference.oracle import CHUNK, decode_one, new_cache, pick, prefill_chunk

MIN_STEPS = 2000  #with fewer steps a pass says too little


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()

@torch.no_grad()
def rope_check(model, lean):
    # every row of the table vs the rotary module called for that one position (what model(...) does)
    x = torch.zeros(1, 1, model.config.hidden_size, dtype=model.dtype, device=model.device)
    t = tally()
    for p in range(lean.cos.shape[1]):
        c, s = model.model.rotary_emb(x, torch.tensor([[p]], device=model.device))
        add(t, compare(c, lean.cos[:, p:p + 1]), f"cos {p}")
        add(t, compare(s, lean.sin[:, p:p + 1]), f"sin {p}")
    return t


@torch.no_grad()
def diagnose(model, chain, cache, ids):
    # the buffers of the chain (engine/executor.py) still hold every layer of its last forward, which had
    # the tokens ids. redo it eagerly from the same cache without those positions and list the buffers
    # that differ, in run order
    c = copy.deepcopy(cache)
    n = len(ids)
    c.crop(-n)
    past = c.get_seq_length()
    m, dev = model.model, model.device
    found = []
    see = lambda name, a, b: found.append(name) if not compare(a, b)["equal"] else None
    cos, sin = m.rotary_emb(chain.hs[0], torch.arange(past, past + n, device=dev)[None])
    h = m.embed_tokens(torch.as_tensor(ids, device=dev)[None])
    see("cos", chain.cos, cos)
    see("sin", chain.sin, sin)
    see("embed", chain.hs[0], h)
    mask = chunk_mask(model, c, h)  #there is none for one token
    for i, (layer, _, qkv, _) in enumerate(chain.layers):
        q, k, v = part_a(layer, h, cos, sin)
        for name, x, y in zip("qkv", qkv, (q, k, v)):
            see(f"layer {i} part A {name}", x, y)
        keys, values = c.update(k, v, i)
        h = part_b(layer, h, hf_attention(layer.self_attn, q, keys, values, mask))
        see(f"layer {i} part B", chain.hs[i + 1], h)
    see("head", chain.logits, model.lm_head(m.norm(h)))
    return found[:30]


def ms(xs):
    xs = sorted(xs)
    return {"p50": round(statistics.median(xs), 3), "p90": round(xs[math.ceil(0.9 * len(xs)) - 1], 3),
            "min": round(xs[0], 3), "n": len(xs)}



@torch.no_grad()
def run(model, reqs, device, steps, graphs=False):
    t0 = time.perf_counter()
    name2 = "graph" if graphs else "lean"
    on_gpu = torch.cuda.is_available()
    mem0 = torch.cuda.memory_allocated() if on_gpu else 0
    lean = GraphExecutor(model) if graphs else Lean(model)
    sync(device)
    build_s = time.perf_counter() - t0  # graph capture time when graphs is on
    # what the build keeps: graph pool, fixed buffers and the cublas workspaces of the streams it used
    build_mib = round((torch.cuda.memory_allocated() - mem0) / 2**20, 2) if on_gpu else None
    logits, kv = tally(), tally()
    per, wall = {}, {"model": [], name2: []}
    tokens_differ = n = 0
    diag = None
    for r in reqs:
        rid = r["request_id"]
        ids = torch.tensor(r["prompt_ids"], dtype=torch.long, device=device)
        c1 = new_cache(model)
        for s in range(0, len(ids), CHUNK):
            row = prefill_chunk(model, c1, ids[s:s + CHUNK])
        c2 = copy.deepcopy(c1)  # both paths start from the same bits
        tok = pick(row)
        before = logits["unequal"]
        for i in range(steps):
            out = {}
            #take turns going first, so neither path always gets the warmer gpu
            for name in (("model", name2) if i % 2 == 0 else (name2, "model")):
                sync(device)
                t0 = time.perf_counter()
                out[name] = decode_one(model, c1, tok, device) if name == "model" else lean.decode(c2, tok)
                sync(device)
                wall[name].append((time.perf_counter() - t0) * 1e3)
            same = add(logits, compare(out["model"], out[name2]), f"{rid} step {i}")
            if not same and graphs and diag is None:
                diag = {"where": f"{rid} step {i}", "differs": diagnose(model, lean.one, c2, [tok])}
            tokens_differ += pick(out["model"]) != pick(out[name2])
            tok = pick(out["model"])
            n += 1

        for li, (a, b) in enumerate(zip(c1.layers, c2.layers)):
            add(kv, compare(a.keys, b.keys), f"{rid} layer {li} keys")
            add(kv, compare(a.values, b.values), f"{rid} layer {li} values")
        per[rid] = {"prompt": len(ids), "steps": steps, "kv_end": c1.get_seq_length(),
                    "unequal_rows": logits["unequal"] - before}
    diff = [a - b for a, b in zip(wall["model"], wall[name2])]
    res = {"decode_steps": n, "logits": logits, "tokens_differ": tokens_differ, "kv_cache": kv,
           "rope_table": rope_check(model, lean), "prompts": per,
           "wall_ms": {"model": ms(wall["model"]), name2: ms(wall[name2]), f"model_minus_{name2}": ms(diff)}}
    if graphs:
        res.update(graphs=lean.graphs, build_s=round(build_s, 2), build_mib=build_mib, diagnosis=diag)
    return res


@torch.no_grad()
def run_chunks(model, reqs, device, steps=5, extra=20):
    ex = GraphExecutor(model)
    on_gpu = torch.cuda.is_available()
    sync(device)
    mem0, t0 = torch.cuda.memory_allocated() if on_gpu else 0, time.perf_counter()
    bad = sorted(ex.build_chunks())  # includes its own quick check of every chain
    sync(device)
    build_s = time.perf_counter() - t0
    build_mib = round((torch.cuda.memory_allocated() - mem0) / 2**20, 2) if on_gpu else None

    rng = random.Random(7)
    top = min(model.config.vocab_size, 151643)
    sizes = [768] * extra + [rng.randrange(1, 768) for _ in range(2 * extra)]
    reqs = reqs + [{"request_id": f"r{i}", "prompt_ids": [rng.randrange(top) for _ in range(n)]} for i, n in enumerate(sizes)]
    chunks, short, after, kv = tally(), tally(), tally(), tally()
    wall, small, diag, tokens_differ = {}, {}, None, 0
    for r in reqs:
        rid = r["request_id"]
        ids = torch.tensor(r["prompt_ids"], dtype=torch.long, device=device)
        c1, c2 = new_cache(model), new_cache(model)
        for s in range(0, len(ids), CHUNK):
            piece = ids[s:s + CHUNK]
            full = len(piece) == CHUNK
            t = (wall.setdefault(s, {"model": [], "graph": []}) if full
                 else small.setdefault(rows_for(len(piece)) or 0, {"model": [], "graph": []}))
            for name in (("model", "graph") if chunks["compared"] % 2 == 0 else ("graph", "model")):
                sync(device)
                t0 = time.perf_counter()
                if name == "model":  # the oracle's call, here with all its rows
                    want = model(input_ids=piece[None], past_key_values=c1, use_cache=True, logits_to_keep=0).logits
                else:
                    row2 = ex.prefill_graph(c2, piece)
                sync(device)
                t[name].append((time.perf_counter() - t0) * 1e3)
            row = want[0, -1]
            tokens_differ += pick(row) != pick(row2)
            if not full:
                add(short, compare(row, row2), f"{rid} chunk {s // CHUNK} with {len(piece)} tokens")
                continue
            same = add(chunks, compare(want, ex.chunks[CHUNK].logits), f"{rid} chunk {s // CHUNK}")
            if not same and diag is None and CHUNK not in ex.bad:
                diag = {"where": f"{rid} chunk {s // CHUNK}", "differs": diagnose(model, ex.chunks[CHUNK], c2, piece)}
        tok = pick(row)
        for i in range(steps):  #decode graphs right after the chunk graphs
            row = decode_one(model, c1, tok, device)
            add(after, compare(row, ex.decode(c2, tok)), f"{rid} step {i}")
            tok = pick(row)
        for li, (a, b) in enumerate(zip(c1.layers, c2.layers)):
            add(kv, compare(a.keys, b.keys), f"{rid} layer {li} keys")
            add(kv, compare(a.values, b.values), f"{rid} layer {li} values")
    # what the simulator reads for a chunk through the graphs (engine/costs.py)
    small.pop(0, None)  # the lengths without graphs, both ways are the model there
    p50 = lambda key, d: [{key: k, "wall_ms": ms(t["graph"])["p50"]} for k, t in sorted(d.items())]
    table = lambda d: {k: {a: ms(v) for a, v in t.items()} for k, t in sorted(d.items())}
    return {"chunks": chunks, "short_chunks": short, "rows": chunks["compared"] * CHUNK, "after": after, "kv_cache": kv,
            "tokens_differ": tokens_differ, "bad_chains": bad, "wall_ms": table(wall), "short_wall_ms": table(small),
            "costs": p50("past", wall), "short_costs": p50("rows", small), "graphs": ex.graphs, "build_s": round(build_s, 2), "build_mib": build_mib, "diagnosis": diag}


def main():
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("--steps", type=int, default=70, help="decode steps per prompt")
    ap.add_argument("--graphs", action="store_true", help="test the CUDA graph decode of engine/executor.py")
    ap.add_argument("--chunks", action="store_true", help="test the CUDA graph prefill of engine/executor.py")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    name = "chunk_bitwise" if args.chunks else "graph_bitwise" if args.graphs else "lean_bitwise"
    out = Path(args.out) if args.out else ROOT / "results" / f"{name}_{where()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    model = load_model(args)
    reqs = prompts(model.config.vocab_size, args.quick)
    fn = ALL_ATTENTION_FUNCTIONS.get_interface(model.config._attn_implementation, eager_attention_forward)
    rec = {"environment": env_record(model, args), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "git_commit": git_commit(), "attention_function": f"{fn.__module__}.{fn.__name__}",
           "gpu_start": gpu_state()}
    t0 = time.perf_counter()
    if args.chunks:
        rec.update(run_chunks(model, reqs, args.device, extra=2 if args.quick else 20))
        rec["gpu_end"], rec["seconds"] = gpu_state(), round(time.perf_counter() - t0, 1)
        rec["pass"] = (not any(rec[k]["unequal"] for k in ("chunks", "short_chunks", "after", "kv_cache"))
                       and rec["tokens_differ"] == 0 and not rec["bad_chains"])
        out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
        print("PASS" if rec["pass"] else "FAIL", f"{rec['chunks']['compared']} full chunks ({rec['rows']} logits rows), chunks that differ "
              f"{rec['chunks']['unequal']}, short chunks {rec['short_chunks']['unequal']} of {rec['short_chunks']['compared']}, rows after them {rec['after']['unequal']} of {rec['after']['compared']}, kv tensors "
              f"{rec['kv_cache']['unequal']} of {rec['kv_cache']['compared']}; the chunk graphs keep {rec['build_mib']} MiB, built in {rec['build_s']} s")
        for past, t in rec["wall_ms"].items():
            print(f"  past {past:3d}: wall p50 model {t['model']['p50']:.2f} ms, graph {t['graph']['p50']:.2f} ms ({t['graph']['n']} chunks)")
        for R, t in rec["short_wall_ms"].items():
            print(f"  {R:3d} rows: wall p50 model {t['model']['p50']:.2f} ms, graph {t['graph']['p50']:.2f} ms ({t['graph']['n']} chunks)")
        if rec["bad_chains"]:
            print("chains that failed the check at the start:", rec["bad_chains"])
        if rec["diagnosis"]:
            print("first difference at", rec["diagnosis"]["where"], rec["diagnosis"]["differs"][:3])
        print("wrote", out)
        sys.exit(0 if rec["pass"] else 1)
    rec.update(run(model, reqs, args.device, args.steps, args.graphs))
    rec["gpu_end"] = gpu_state()
    rec["seconds"] = round(time.perf_counter() - t0, 1)

    bits_ok = (rec["logits"]["unequal"] == 0 and rec["kv_cache"]["unequal"] == 0 and rec["tokens_differ"] == 0
               and rec["rope_table"]["unequal"] == 0)
    enough = rec["decode_steps"] >= MIN_STEPS
    rec["pass"] = bits_ok and (enough or args.quick)
    w, name2 = rec["wall_ms"], "graph" if args.graphs else "lean"
    rec["summary"] = (f"{rec['decode_steps']} decode steps, logits rows differ {rec['logits']['unequal']}, "
                      f"kv tensors differ {rec['kv_cache']['unequal']}, tokens differ {rec['tokens_differ']}, "
                      f"rope rows differ {rec['rope_table']['unequal']}; wall p50 model {w['model']['p50']} ms, "
                      f"{name2} {w[name2]['p50']} ms")
    if args.graphs and rec["build_mib"] is not None:
        rec["summary"] += f"; the graph build keeps {rec['build_mib']} MiB"
    if args.graphs and rec["diagnosis"]:
        rec["summary"] += f"; first difference at {rec['diagnosis']['where']}: {rec['diagnosis']['differs'][:3]}"
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print("PASS" if rec["pass"] else "FAIL", rec["summary"])
    if bits_ok and not enough and not args.quick:
        print(f"only {rec['decode_steps']} steps, the test needs at least {MIN_STEPS}")
    print("wrote", out)
    sys.exit(0 if rec["pass"] else 1)


if __name__ == "__main__":
    main()
