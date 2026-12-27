"""Batched decode and mixed batches on a T4: how far the logits drift, how many tokens flip, what a forward costs

  python audit/batch_bits.py        # writes results/partb/bits_<place>.json

The engine's own code runs here (engine/batch.py), not the hand written step of the audit:
- batched: M streams (M = 2 to 8) are fed the oracle's tokens for --steps steps, once one by one and once in
  one forward. The batched side keeps its own KV, so the drift can build up like in the engine
- mixed: a prompt is prefilled in chunks of 128 or 256 tokens while n streams decode in the same forwards,
  against the same work done one by one in the oracle's shape
A flip is a row whose argmax is not the oracle's. Margins are top1 - top2 of the oracle row

The costs part times both kinds of forward (streams, KV length, tokens in the chunk), the simulator reads
it. The self test of the auto setting runs too, plus one check that a tie in a batch still goes to the lowest id
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from audit.common import add, compare, tally
from bench.env_check import TARGET, TARGET_REVISION, load_inputs, where
from bench.profile_costs import cut_back, filled_cache, timed
from bench.run_practice import git_commit, gpu_state
from engine.batch import M_MAX, self_test
from engine.executor import GraphExecutor
from reference.oracle import CHUNK


def tall():
    return {**tally(), "flips": 0, "flip_margins": [], "max_steps": 0}

def look(t, got, want, name):
    # one row against the oracle's row, drift also in fp16 steps of the top logit
    c = compare(got, want)
    add(t, c, name)
    top = torch.topk(want.float(), 2).values
    size = torch.finfo(want.dtype).eps * 2 ** torch.floor(torch.log2(top[0].abs())).item()
    t["max_steps"] = max(t["max_steps"], round((c["max_abs"] or 0.0) / size, 2))
    if torch.argmax(got) != torch.argmax(want):
        t["flips"] += 1
        t["flip_margins"].append(round((top[0] - top[1]).item(), 5))


@torch.no_grad()
def start(ex, ids):
    # cache and first token after a normal prefill
    c = ex.new_cache()
    ids = torch.tensor(ids, device=ex.device)
    for s in range(0, len(ids), CHUNK):
        row = ex.prefill(c, ids[s:s + CHUNK])
    return c, torch.argmax(row).item()



def batched_drift(ex, prompts, steps):
    out = {}
    for M in range(2, M_MAX + 1):
        t = tall()
        one = [start(ex, prompts[(j + M) % len(prompts)]) for j in range(M)]  #every M gets diffrent prompts
        two = [start(ex, prompts[(j + M) % len(prompts)])[0] for j in range(M)]
        toks = [x[1] for x in one]
        for i in range(steps):
            want = [ex.decode(c, tok).clone() for (c, _), tok in zip(one, toks)]
            got = ex.decode_batch(two, toks)
            for j in range(M):
                look(t, got[j], want[j], f"step {i} row {j}")
            toks = [torch.argmax(w).item() for w in want]  # both sides go on with the oracle's token
        out[M] = t
        print(f"batched M {M}: {t['unequal']}/{t['compared']} rows differ, max {t['max_abs']:.4f}, {t['flips']} flips", flush=True)
    return out


def mixed_drift(ex, prompts, longs, points=((1, 128), (4, 128), (7, 128), (7, 256))):
    out = []
    for n, size in points:
        dec, first = tall(), tall()
        for k, ids in enumerate(longs):
            mine = [prompts[(j + k) % len(prompts)] for j in range(n)]
            one, two = [start(ex, p) for p in mine], [start(ex, p)[0] for p in mine]
            toks = [x[1] for x in one]
            a, b = ex.new_cache(), ex.new_cache()
            ids = torch.tensor(ids, device=ex.device)
            for s in range(0, len(ids), size):
                for i in range(s, min(s + size, len(ids)), CHUNK):  #the oracle side stays at 128
                    row = ex.prefill(a, ids[i:i + CHUNK]).clone()
                want = [ex.decode(c, tok).clone() for (c, _), tok in zip(one, toks)]
                got = ex.mixed(b, ids[s:s + size], two, toks)
                for j in range(n):
                    look(dec, got[1 + j], want[j], f"prompt {k} at {s} row {j}")
                toks = [torch.argmax(w).item() for w in want]
            look(first, got[0], row, f"prompt {k}")  # only the last chunk's row picks a token
        out.append({"n": n, "chunk": size, "decode_rows": dec, "first_tokens": first})
        print(f"mixed {size} + {n}: decode rows {dec['unequal']}/{dec['compared']} differ (max {dec['max_abs']:.4f}, {dec['flips']} flips), "
              f"first tokens {first['unequal']}/{first['compared']} (max {first['max_abs']:.4f}, {first['flips']} flips)", flush=True)
    return out


def costs(ex, model, ids, device, repeat, kvs=(128, 384, 768), news=(64, 128, 256), pasts=(0, 128, 640), ns=(1, 4, 7)):
    batch, mixed, alone = [], [], []
    show = lambda name, rows: print(f"{name}: wall " + " ".join(f"{r['wall_ms']:.1f}" for r in rows), flush=True)
    for L in kvs:
        caches = [filled_cache(model, ids, L) for _ in range(M_MAX)]
        back = lambda: [cut_back(c, L) for c in caches]
        for M in range(1, M_MAX + 1):
            f = (lambda: ex.decode(caches[0], 17)) if M == 1 else (lambda: ex.decode_batch(caches[:M], [17] * M))
            batch.append({"n": M, "kv": L, **timed(f, device, repeat, reset=back)})
        show(f"batched kv {L}", batch[-M_MAX:])
    for P in pasts:
        caches = [filled_cache(model, ids, 256) for _ in range(M_MAX - 1)]
        big = filled_cache(model, ids, P)

        def back():
            cut_back(big, P)
            for c in caches:
                cut_back(c, 256)
        # the normal 128 chunk of the same session, to compare with
        alone.append({"past": P, "new": CHUNK, **timed(lambda: ex.prefill(big, ids[P:P + CHUNK]), device, repeat, reset=back)})
        for new in news:
            for n in ns:
                f = lambda: ex.mixed(big, ids[P:P + new], caches[:n], [17] * n)
                mixed.append({"past": P, "new": new, "n": n, **timed(f, device, repeat, reset=back)})
            show(f"mixed past {P} chunk {new}", mixed[-len(ns):])
    return {"batch": batch, "mixed": mixed, "chunk_alone": alone}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16).to("cuda").eval()
    rec = run(model, load_inputs(), "cuda", args.steps, args.repeat)
    out = Path(args.out) if args.out else ROOT / "results" / "partb" / f"bits_{where()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print("wrote", out)

def run(model, inputs, device, steps, repeat, **points):
    t0 = time.perf_counter()
    ex = GraphExecutor(model, device)
    used = lambda: torch.cuda.memory_allocated() / 2**20 if device.startswith("cuda") else 0.0
    a = used()
    ex.build_batches()
    rec = {"place": where(), "git_commit": git_commit(), "time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
           "steps": steps, "batch_build_mib": round(used() - a, 2), "self_test": self_test(ex), "gpu_start": gpu_state()}
    print("self test:", "equal bits" if rec["self_test"] else "bits differ, the auto setting stays off")
    ties = torch.zeros(4, model.config.vocab_size, dtype=model.dtype, device=device)
    for j in range(4):
        ties[j, [5 + 7 * j, 100 + j, -1]] = 3.0
    rec["ties_go_to_lowest_id"] = torch.argmax(ties, dim=-1).tolist() == [5, 12, 19, 26]

    short = [r["prompt_ids"][:300] for w in inputs.values() for r in w]
    long = [r["prompt_ids"] for w in inputs.values() for r in w if len(r["prompt_ids"]) >= 384]
    rec["batched"] = batched_drift(ex, short, steps)
    rec["mixed"] = mixed_drift(ex, short, long)
    ids = torch.tensor([t for r in inputs["pressure"] for t in r["prompt_ids"]][:900], device=device)  # enough for 640 + 256
    rec["costs"] = costs(ex, model, ids, device, repeat, **points)
    rec["gpu_end"] = gpu_state()
    rec["run_s"] = round(time.perf_counter() - t0, 1)
    return rec


if __name__ == "__main__":
    main()
