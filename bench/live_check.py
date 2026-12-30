"""Two small traces for a quick look at the engine on one T4

  python bench/live_check.py                      # optimized
  python bench/live_check.py --variants baseline,optimized,ablation

- burst: 4 short requests. The third has a last chunk of 72 tokens and the fourth repeats the first prompt a
  bit later, so it gets its first token from the prefix cache
- pressure: 4 running streams, after the 4th token of one of them 2 prompts of 768 tokens arrive

It prints the commit times of every request, compares every token with the oracle and shows the forwards
inside the worst gap. In a notebook load() once, then show() as often as you like
"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from bench.driver import run_replay, warmup
from bench.env_check import TARGET, TARGET_REVISION, load_inputs
from bench.run_practice import make_factories
from reference.oracle import oracle_tokens


def mini_traces():
    data = load_inputs()
    b = {r["request_id"]: r["prompt_ids"] for r in data["burst"]}
    p = {r["request_id"]: r["prompt_ids"] for r in data["pressure"]}
    req = lambda name, at, ids, n, **kw: {"request_id": name, "arrival_ms": at, "prompt_ids": ids, "output_tokens": n, **kw}
    burst = [req("r0", 0, b["b0"], 12), req("r1", 0, b["b3"], 12), req("r2", 80, b["b1"][:200], 12),
             req("r3", 600, b["b0"], 12)]
    pressure = [req(f"s{i}", 0, p[f"s{i}"], 24, steady=True) for i in range(4)]
    pressure += [req("p0", 0, p["p0"], 8), req("p1", 40, p["p1"], 8)]
    return {"burst": burst, "pressure": pressure}


def load(variants=("optimized",)):
    # model, oracle tokens and graphs, so show() only runs the replays
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16).to("cuda").eval()
    return prepare(model, "cuda", variants)


def prepare(model, device, variants):
    ctx = SimpleNamespace(target=model, device=device, eos_id=model.config.eos_token_id, max_active=8)
    traces = mini_traces()
    f = make_factories(ctx, variants)
    for v in f:
        warmup(f[v])
    right = {w: oracle_tokens(model, t, device) for w, t in traces.items()}
    return SimpleNamespace(factories=f, traces=traces, oracle=right)


def show(live, workloads=("burst", "pressure")):
    ok = True
    for w in workloads:
        for v, make in live.factories.items():
            warmup(make)
            eng = make()
            res = run_replay(eng, live.traces[w], w == "pressure")
            print(f"\n{w}, {v}: times in ms since the start of the replay")
            for r in live.traces[w]:
                k = r["request_id"]
                com, same = res["commits"][k], res["tokens"][k] == live.oracle[w][k]
                ok = ok and same
                print(f"  {k:3s} {len(r['prompt_ids']):3d} tokens  arrives {res['sched'][k]:6.0f}  first token after "
                      f"{com[0] - res['sched'][k]:6.0f}  {'tokens equal to the oracle' if same else 'WRONG TOKENS'}")
                print("      commits: " + " ".join(f"{t:.0f}" for t in com))
            if w == "pressure":
                worst_gap(live.traces[w], res, getattr(eng, "trace", None))
    print("\nALL TOKENS EQUAL TO THE ORACLE" if ok else "\nWRONG TOKENS, see above")
    return ok


def worst_gap(reqs, res, trace):
    # the longest pause of a steady stream and what ran in it
    gaps = [(b - a, a, b, r["request_id"]) for r in reqs if r.get("steady")
            for a, b in zip(res["commits"][r["request_id"]], res["commits"][r["request_id"]][1:])]
    gap, a, b, k = max(gaps)
    print(f"  worst gap of a running stream: {gap:.0f} ms ({k}, from {a:.0f} to {b:.0f})")
    if trace is None:  # the baseline has no trace log
        return
    for x in trace.records(res["t0"]):
        if x["type"] == "forward" and x["start"] >= a - 1 and x["end"] <= b + 1:
            print(f"    {x['start']:6.0f} {x['kind']:8s} {x['req']:3s} {x['new']:3d} tokens  {x['end'] - x['start']:5.1f} ms")



if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="optimized")
    args = ap.parse_args()
    sys.exit(0 if show(load(args.variants.split(","))) else 1)
