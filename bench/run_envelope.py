"""Robustness run on a T4: traces over the whole envelope, every token against the oracle

  python bench/run_envelope.py                 # 32 traces and the 3 worst cases, all variants
  python bench/run_envelope.py --n 0 --variants optimized,ablation --out results/robustness/worst_kaggle.json
  python bench/run_envelope.py --no-worst --public --variants baseline,optimized,batched,mixed --out results/partb/traces_kaggle.json

--variants takes every name engine/config.py knows. batched, mixed, lookup and draft change bits (class G), also
under the guard, so their wrong tokens are counted and cost points in the summary but do not fail the
run. Everything else still does

Every trace goes through the practice driver once per variant (the order rotates). After each replay
problems() looks at the recorded times and tokens again, on its own, so it does not trust the driver's
live checks: exact tokens, token counts, at most 8 commits per request per step, no commit before the
request was delivered and the end inside 90 s. The memory still held after a replay has to stay the same

Writes results/robustness/envelope_<place>.json after every trace, so a lost session keeps what is done.
The timings are one run per variant: good for the time limit and a rough ratio, not for the reported numbers
"""
import argparse
import gc
import hashlib
import json
import sys
import time
from bisect import bisect_left
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from bench.driver import LIMIT_MS, MAX_COMMITS, RuleError, warmup
from bench.env_check import load_inputs, where
from bench.envelope import EOS, coverage, make_traces, worst_traces
from bench.metrics import latency_points, trial_metrics
from bench.run_practice import git_commit, make_factories, timed_replay, to_trial
from engine.config import same_bits, setting
from engine.trace import KEYS
from reference.oracle import oracle_tokens

KEY = {"burst": "ttft_p95", "pressure": "gap_p95"}  # the scored metric of each kind
HELD_MIB = 1.0  # how much the memory held between two replays may move
COUNTS = ("guard_events", "replay_forwards", "guard_checked", "guard_slips", "drafted", "accepted", "twin_hits")


def wrong_tokens(res, want):
    # request -> index of its first token that is not the oracle's
    return {k: next(i for i, (a, b) in enumerate(zip(res["tokens"][k], w)) if a != b)
            for k, w in want.items() if len(res["tokens"].get(k, [])) == len(w) and res["tokens"][k] != w}


def problems(reqs, res, want, limit_ms=LIMIT_MS):
    # everything that is wrong with one replay, from its records only
    out = [f"{k}: token {i} is {res['tokens'][k][i]}, the oracle has {want[k][i]}" for k, i in wrong_tokens(res, want).items()]
    ends = [s[1] for s in res["steps"]]
    for r in reqs:
        k = r["request_id"]
        toks, com = res["tokens"].get(k, []), res["commits"].get(k, [])
        if len(toks) != r["output_tokens"] or len(com) != len(toks):
            out.append(f"{k}: {len(toks)} tokens and {len(com)} commits, expected {r['output_tokens']}")
            continue
        if com != sorted(com):
            out.append(f"{k}: commit times go back")
        t = res["delivered"].get(k)
        if t is None or t < res["sched"][k] or com[0] < t:
            out.append(f"{k}: delivered at {t}, released at {res['sched'][k]}, first commit at {com[0]}")
        per_step = Counter(bisect_left(ends, c) for c in com)  #the step each commit fell into
        if max(per_step.values()) > MAX_COMMITS:
            out.append(f"{k}: {max(per_step.values())} commits in one step")
    if ends and ends[-1] > limit_ms:
        out.append(f"finished after {ends[-1]:.0f} ms, the limit is {limit_ms:.0f}")
    return out


def held_mib():
    gc.collect()
    return torch.cuda.memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0

def digest(reqs):
    # a short hash of the trace, so two runs can prove they used the same one
    return hashlib.sha1(json.dumps(reqs, sort_keys=True).encode()).hexdigest()[:12]

def changes_bits(v):
    return v != "baseline" and not same_bits(setting(v))


def by_content(rows, reqs):
    # draft tokens per kind of prompt: kind -> [forwards that checked some, draft tokens in them, right ones]
    kind = {r["request_id"]: r.get("content", "public") for r in reqs}
    out = {}
    for x in rows:
        if x["kind"] == "verify":
            n = out.setdefault(kind[x["req"]], [0, 0, 0])
            for i, a in enumerate((1, x["new"] - 1, x["commit"] - 1)):  #one token of the commit is the free one
                n[i] += a
    return out


def run_trace(model, tr, factories, device, vocab, shift=0, eos=EOS):
    reqs, pressure = tr["requests"], tr["kind"] == "pressure"
    want = oracle_tokens(model, reqs, device)
    row = {"name": tr["name"], "kind": tr["kind"], "release": tr["release"], "requests": len(reqs),
           "prompt_tokens": sum(len(r["prompt_ids"]) for r in reqs),
           "output_tokens": sum(r["output_tokens"] for r in reqs), "sha1": digest(reqs),
           "eos_in_output": sum(eos in t[:-1] for t in want.values()),  #requests that go on after an EOS
           "variants": {}}
    steady = [r["request_id"] for r in reqs if r.get("steady")]
    names = list(factories)
    k = shift % len(names)
    for v in names[k:] + names[:k]:
        broken = None
        try:
            res, peak, before, after = timed_replay(factories[v], reqs, pressure, vocab)
        except RuleError as e:  #a broken rule or the time limit. the other replays still run
            broken = f"driver: {e}"
        if broken:  # not inside the except block: untill it ends the traceback holds the engine and its KV
            row["variants"][v] = {"problems": [broken], "held_mib": round(held_mib(), 2)}
            continue
        end = res["steps"][-1][1]
        wrong = wrong_tokens(res, want)
        x = {"problems": problems(reqs, res, {} if changes_bits(v) else want), "wrong": wrong, "end_ms": round(end, 1), "headroom": round(LIMIT_MS / end, 2)}
        x.update({a: round(b, 2) for a, b in trial_metrics(to_trial(res, peak), steady).items()})
        x["max_step_ms"] = round(max(b - a for a, b, _, _ in res["steps"]), 2)
        if res["trace"] is not None:
            c = res["trace"].counts
            x.update({a: c[a] for a in ("prefix_hit_tokens", "full_hits")})
            x.update({a: c[a] for a in COUNTS if a in c}, forwards=res["trace"].summary()["forwards"])
            if "drafted" in c and not setting(v)["guard"]:  # a guard cuts commits, then this count is not clean
                x["drafts"] = by_content([dict(zip(KEYS, a)) for a in res["trace"].rows], reqs)
            if res["trace"].events:
                x["guard"] = res["trace"].events
        x["gpu"] = [before, after]
        del res
        x["held_mib"] = round(held_mib(), 2)
        row["variants"][v] = x
    return row



def points(rows, v):
    # what the scoring rules give one variant on these traces: exactness of 30, burst and pressure of 20
    exact, lat = [], {"burst": [], "pressure": []}
    for r in rows:
        b, x = r["variants"]["baseline"], r["variants"][v]
        if "end_ms" not in b:
            continue  #no valid baseline, nothing to compare
        done = "end_ms" in x
        exact.append(1 - len(x["wrong"]) / r["requests"] if done else 0)
        ok = done and not x["wrong"] and x["makespan"] <= 1.25 * b["makespan"]
        if ok and r["kind"] == "pressure":
            ok = x["ttft_p95"] <= 1.25 * b["ttft_p95"]
        key = KEY[r["kind"]]
        lat[r["kind"]].append(latency_points(b[key], x[key]) if ok else 0)
    mean = lambda xs: sum(xs) / len(xs) if xs else 0
    out = {"exact": 30 * mean(exact), "burst": mean(lat["burst"]), "pressure": mean(lat["pressure"])}
    out["total"] = sum(out.values())
    return {k: round(a, 2) for k, a in out.items()}


def finish(rows, variants):
    # totals over all traces, plus the ratio to the baseline when it ran
    out = {"traces": len(rows), "requests": sum(r["requests"] for r in rows),
           "eos_in_output": sum(r["eos_in_output"] for r in rows)}
    for v in variants:
        xs = [r["variants"][v] for r in rows]
        done = [x for x in xs if "end_ms" in x]
        held = [x["held_mib"] for x in xs]
        s = {"traces_with_problems": sum(bool(x["problems"]) for x in xs),
             "wrong_requests": sum(len(x.get("wrong", {})) for x in xs),
             "held_mib": [min(held), max(held)]}
        if done:
            s.update(slowest_ms=max(x["end_ms"] for x in done), least_headroom=min(x["headroom"] for x in done),
                     peak_mib=max(x["peak_mib"] for x in done))
            s.update({a: sum(x.get(a, 0) for x in done) for a in COUNTS if any(a in x for x in done)})
        if v != "baseline" and "baseline" in variants:
            s["points"] = points(rows, v)
            for kind, key in KEY.items():
                q = [r["variants"]["baseline"][key] / r["variants"][v][key] for r in rows if r["kind"] == kind
                     and key in r["variants"][v] and key in r["variants"]["baseline"]]
                if q:
                    s[f"{kind}_ratio"] = {"min": round(min(q), 2), "median": round(sorted(q)[len(q) // 2], 2),
                                          "below_2x": sum(a < 2 for a in q), "traces": len(q)}
        out[v] = s
    held = [x["held_mib"] for r in rows for x in r["variants"].values()]
    out["held_mib_spread"] = round(max(held) - min(held), 2)
    out["ok"] = out["held_mib_spread"] <= HELD_MIB and not any(out[v]["traces_with_problems"] for v in variants)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variants", default="baseline,optimized,ablation")
    ap.add_argument("--no-worst", action="store_true", help="skip the 3 worst case traces")
    ap.add_argument("--public", action="store_true", help="also the two public traces")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM
    from bench.env_check import TARGET, TARGET_REVISION
    model = AutoModelForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16)
    model = model.to("cuda").eval()
    vocab = model.config.vocab_size
    ctx = SimpleNamespace(target=model, device="cuda", eos_id=model.config.eos_token_id, max_active=8)
    public = load_inputs()
    text = [t for w in public.values() for r in w for t in r["prompt_ids"]]

    traces = make_traces(args.n, args.seed, vocab, text)
    if not args.no_worst:
        traces = worst_traces(args.seed, vocab) + traces  # first, a problem with the limit shows early
    cover = coverage(traces)
    if args.public:
        traces = [{"name": f"public-{w}", "kind": w, "release": "public", "requests": public[w]} for w in ("burst", "pressure")] + traces
    variants = args.variants.split(",")
    factories = make_factories(ctx, variants)
    for f in factories.values():
        warmup(f, vocab=vocab)  #builds the graphs, so they are not counted as a leak later

    out = Path(args.out) if args.out else ROOT / "results" / "robustness" / f"envelope_{where()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    rec = {"place": where(), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "git_commit": git_commit(), "time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
           "seed": args.seed, "n": args.n, "coverage": cover, "rows": []}
    t0 = time.perf_counter()
    for i, tr in enumerate(traces):
        row = run_trace(model, tr, factories, "cuda", vocab, shift=i)
        rec["rows"].append(row)
        rec["summary"] = finish(rec["rows"], variants)
        rec["run_s"] = round(time.perf_counter() - t0, 1)
        out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
        print(f"{i + 1}/{len(traces)} {tr['name']:15s} {row['requests']:2d} requests  " + "  ".join(
            f"{v} {x.get('end_ms', 0) / 1000:.1f}s {'ok' if not x['problems'] else 'PROBLEM'}"
            for v, x in row["variants"].items()), flush=True)

    for row in rec["rows"]:
        for v, x in row["variants"].items():
            for p in x["problems"][:5]:
                print(f"problem in {row['name']} {v}: {p}")
    print(json.dumps(rec["summary"], indent=1))
    print("wrote", out)
    print("ALL OK" if rec["summary"]["ok"] else "PROBLEMS, see above")
    sys.exit(0 if rec["summary"]["ok"] else 1)


if __name__ == "__main__":
    main()
