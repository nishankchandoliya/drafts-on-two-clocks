"""Quick synthetic traces: our variants against the oracle on traces we make up

  python bench/synthetic.py                  # 20 traces, both variants, writes results/synthetic/check_<place>.json
  python bench/synthetic.py --n 5 --variants optimized,v1,no-prefix,ablation

The traces stay inside the envelope of the brief (bench/envelope.py is the bigger generator with
every edge case): burst traces with 1 to 16 requests, pressure traces with exactly 4 steady streams
and 1 to 12 others, prompt lengths on the chunk edges (1, 127, 128, 129, 255, 256, ..., 767, 768) or uniform up
to 768, outputs 1 to 64, releases all at 0, in waves or spread out. Prompts often share blocks with
earlier ones: identical, aligned and non-aligned prefixes and near matches (one token changed), so
the prefix cache has real work. Content is random ids or windows of the public prompts

Every trace runs through the real driver for each variant, so the rule checks run too. Then every
token is compared with the oracle (each request alone)
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from bench.driver import run_replay, warmup
from bench.env_check import load_inputs, where
from reference.oracle import oracle_tokens

EDGES = [1, 2, 127, 128, 129, 255, 256, 257, 383, 384, 385, 511, 512, 640, 767, 768]
NORMAL_IDS = 151643  # qwen2.5 ids below eos are the ordinary tokens, the rest are special


class Maker:
    def __init__(self, seed, vocab, text=None):
        self.rng = random.Random(seed)
        self.hi = min(vocab, NORMAL_IDS)
        self.text = text if vocab > NORMAL_IDS else None  # public token ids only fit the real vocab

    def ids(self, n):
        rng = self.rng
        if self.text and rng.random() < 0.5:
            i = rng.randrange(len(self.text) - n)
            return self.text[i:i + n]
        return [rng.randrange(self.hi) for _ in range(n)]

    def length(self):
        return self.rng.choice(EDGES) if self.rng.random() < 0.5 else self.rng.randint(1, 768)

    def prompt(self, pool):
        rng = self.rng
        r = rng.random()
        if pool and r < 0.15:
            return list(rng.choice(pool))  # identical
        if pool and r < 0.4:
            base = rng.choice(pool)
            if rng.random() < 0.5 and len(base) >= 128:
                k = 128 * rng.randint(1, len(base) // 128)  #aligned: whole blocks
            else:
                k = rng.randint(1, len(base))
            return base[:k] + self.ids(rng.randint(0, 768 - k))
        if pool and r < 0.5:
            near = list(rng.choice(pool))
            i = rng.randrange(len(near))
            near[i] = (near[i] + 1) % self.hi  # near match: one token changed
            return near
        return self.ids(self.length())

    def outputs(self):
        return self.rng.choice([1, 2, 24, 64]) if self.rng.random() < 0.3 else self.rng.randint(1, 64)


    def trace(self, pressure):
        rng = self.rng
        pool, reqs = [], []
        n = rng.randint(1, 12) if pressure else rng.randint(1, 16)
        how = rng.choice(["zero", "waves", "spread"])
        for i in range(n):
            p = self.prompt(pool)
            pool.append(p)
            t = {"zero": 0, "waves": 80 * (i // 3), "spread": rng.randint(0, 1500)}[how]
            reqs.append({"request_id": f"x{i}", "arrival_ms": t, "prompt_ids": p, "output_tokens": self.outputs()})
        if pressure:
            # 4 steady streams from the begining, the others count from the trigger (their 4th token)
            for r in reqs:
                r["steady"] = False
                r["arrival_ms"] = min(r["arrival_ms"], 300)
            steady = []
            for i in range(4):
                p = self.prompt(pool) if rng.random() < 0.5 else self.ids(rng.randint(1, 256))
                pool.append(p)
                steady.append({"request_id": f"s{i}", "arrival_ms": 0, "prompt_ids": p,
                               "output_tokens": rng.randint(12, 64), "steady": True})
            reqs = steady + reqs
        reqs.sort(key=lambda r: r["arrival_ms"])
        return {"kind": "pressure" if pressure else "burst", "release": how, "requests": reqs}


def make_traces(n, seed=0, vocab=151936, text=None):
    m = Maker(seed, vocab, text)
    return [m.trace(pressure=i % 2 == 1) for i in range(n)]



def check(model, traces, factories, device, vocab, log=print):
    out = []
    for i, tr in enumerate(traces):
        reqs = tr["requests"]
        want = oracle_tokens(model, reqs, device)
        row = {"trace": i, "kind": tr["kind"], "release": tr["release"], "requests": len(reqs),
               "prompt_lens": [len(r["prompt_ids"]) for r in reqs], "outputs": [r["output_tokens"] for r in reqs]}
        for v, f in factories.items():
            eng = f()
            res = run_replay(eng, reqs, tr["kind"] == "pressure", vocab=vocab)
            bad = sorted(k for k in want if res["tokens"][k] != want[k])
            c = getattr(getattr(eng, "trace", None), "counts", {})
            row[v] = {"exact": not bad, "differ": bad, "steps": len(res["steps"]),
                      "prefix_hit_tokens": c.get("prefix_hit_tokens", 0), "full_hits": c.get("full_hits", 0)}
        out.append(row)
        log(f"trace {i:2d} {tr['kind']:8s} {len(reqs):2d} requests  " +
            "  ".join(f"{v} {'exact' if row[v]['exact'] else 'DIFFERS'}" for v in factories))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variants", default="optimized,ablation")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM
    from bench.env_check import TARGET, TARGET_REVISION
    from bench.run_practice import make_factories
    model = AutoModelForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16)
    model = model.to("cuda").eval()
    vocab = model.config.vocab_size
    ctx = SimpleNamespace(target=model, device="cuda", eos_id=model.config.eos_token_id, max_active=8)
    public = load_inputs()
    text = [t for w in public.values() for r in w for t in r["prompt_ids"]]
    traces = make_traces(args.n, args.seed, vocab, text)

    factories = make_factories(ctx, args.variants.split(","))
    for f in factories.values():
        warmup(f, vocab=vocab)
    t0 = time.perf_counter()
    rows = check(model, traces, factories, "cuda", vocab)
    ok = all(row[v]["exact"] for row in rows for v in factories)
    rec = {"place": where(), "seed": args.seed, "n": args.n, "variants": list(factories), "all_exact": ok,
           "run_s": round(time.perf_counter() - t0, 1), "traces": rows}
    out = Path(args.out) if args.out else ROOT / "results" / "synthetic" / f"check_{where()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print("wrote", out)
    print("ALL EXACT" if ok else "SOME TOKENS DIFFER, see the file")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
