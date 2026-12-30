"""Many traces over the whole envelope on the simulated clock (CPU)

  python sim/envelope_sim.py                  # 240 traces and the 3 worst cases
  python sim/envelope_sim.py --settings v1,no-sched,v1+g180   # names from engine/config.py
  python sim/envelope_sim.py --settings batched,batched+g100,mixed --out results/partb/envelope_sim.json
  python sim/envelope_sim.py --settings v1+chunks,no-sched+chunks --out results/robustness/chunks_sim.json

The third reads the measured cost of batched and mixed forwards from --bits (audit/batch_bits.py), the last
one the time of the chunks through the graphs from --chunks (audit/lean_bitwise.py --chunks)

Two checks per trace:
- logic: the engine runs a tiny random Qwen2 while the clock moves by the T4 cost table. So the order of
  the forwards is the one a T4 would give and the tokens are real: every one is compared with the
  oracle of the tiny model, plus all the checks of bench/run_envelope.py
- timing: the baseline and every setting with the measured noise of the Colab runs, 3 runs each and
  the medians, like the judge does. From that come the ratio, the points and the two guards per trace

These are simulated times. On the two public traces the simulator is within 5% of the Colab medians of
the first version (printed first and saved as public_check), the T4 run of bench/run_envelope.py checks the rest
"""
import argparse
import json
import statistics
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))  # for tiny_model.py. kaggle has an installed package called tests, it hides ours

import torch

from bench.driver import LIMIT_MS, RuleError
from bench.env_check import load_inputs
from bench.envelope import coverage, make_traces, worst_traces
from bench.metrics import WORKLOADS, latency_points, summary, trial_metrics
from bench.run_envelope import KEY, problems
from engine.config import same_bits, setting
from engine.costs import Costs
from engine.executor import EagerExecutor
from engine.kvcache import PrefixCache
from engine.policy import BaselineOrderPolicy, TwoClockPolicy
from reference.oracle import oracle_tokens
from sim.sim import SimExecutor, simulate, simulate_engine, step_ratios
from sim.sweep import forward_noise, load_costs

COSTS = ROOT / "results" / "costs" / "colab_costs.json"
RUNS = ROOT / "results" / "runs"
V1_RUN = ROOT / "results" / "v1"  # practice run of the first version: noise of every forward and the check below
V1_NAMES = {"baseline": "baseline", "v1": "optimized", "v1-ablation": "ablation"}  #how that file calls them
HIT_MS = 1.5  # one block copied from the prefix cache, median of the Colab practice traces
VOCAB = 256
SETTINGS = "v1,v1-ablation,no-sched,v1+g60+n20+med"


class TinyExecutor(SimExecutor):
    """The simulated executor with a tiny model behind it: T4 times and real tokens"""
    model = None

    def __init__(self, costs, clock, **kw):
        super().__init__(costs, clock, **kw)
        self.real = EagerExecutor(self.model, "cpu")

    def new_cache(self):
        c = super().new_cache()
        c.kv = self.real.new_cache()
        return c

    def prefill(self, cache, ids):
        super().prefill(cache, ids)
        return self.real.prefill(cache.kv, ids)

    def prefill_graph(self, cache, ids):
        super().prefill_graph(cache, ids)
        return self.real.prefill(cache.kv, ids)

    def decode(self, cache, token):
        super().decode(cache, token)
        return self.real.decode(cache.kv, token)

    def block(self, cache, j):
        return self.real.block(cache.kv, j)

    def load(self, cache, kv):
        super().load(cache, kv)
        self.real.load(cache.kv, kv)


def setup(names, bits, chunks=None):
    # everything a worker process needs, every process loads it only once at the begining
    global NAMES, W
    torch.set_num_threads(1)
    from tiny_model import tiny_qwen2
    TinyExecutor.model = tiny_qwen2(vocab=VOCAB)
    NAMES = names
    graph, _ = load_costs(COSTS)
    if any(setting(v)["batched"] or setting(v)["mixed"] for v in names):
        graph.rec["partb"] = json.loads(Path(bits).read_text())["costs"]
    if any(setting(v)["chunk_graphs"] for v in names):
        rec = json.loads(Path(chunks).read_text())
        graph.rec["chunk_graphs"], graph.rec["short_chunks"] = rec["costs"], rec.get("short_costs")
    eager = Costs(json.loads(COSTS.read_text()))  # the baseline decodes with the plain model call
    inputs = load_inputs()
    meta = json.loads((RUNS / "baseline_colab_meta.json").read_text())
    ours = forward_noise(V1_RUN / "practice_traces.jsonl", graph)
    base = {w: step_ratios(eager, inputs[w], w == "pressure", meta, w) for w in WORKLOADS}
    W = {"graph": graph, "eager": eager, "noise": sum(ours.values(), []), "base_noise": sum(base.values(), [])}


def engine_args(v):
    # policy, prefix cache and noise for a setting, like submission.build() does it
    s = setting(v)
    if not s["graphs"] or s["pipeline"] or s["lookup"] or s["draft"]:
        raise ValueError(f"{v}: the simulator has no times for this setting")
    policy = BaselineOrderPolicy()
    if s["scheduler"]:
        policy = TwoClockPolicy(s["gap_ms"], per_stream_ms=s["per_stream_ms"], guess=s["guess"],
                                batched=bool(s["batched"]), mixed=bool(s["mixed"]))
    return dict(policy=policy, prefix=PrefixCache() if s["prefix"] else None, noise=W["noise"], hit_ms=HIT_MS,
                chunk_graphs=s["chunk_graphs"], batched=bool(s["batched"]), mixed=s["mixed"])


def timed(v, reqs, pressure, seed):
    if v == "baseline":
        return simulate(W["eager"], reqs, pressure, noise=W["base_noise"], seed=seed)
    return simulate_engine(W["graph"], reqs, pressure, seed=seed, **engine_args(v))


def times(reqs, pressure, rounds=3):
    steady = [r["request_id"] for r in reqs if r.get("steady")] if pressure else []
    out = {}
    for v in ("baseline", *NAMES):
        ms, ends = [], []
        for seed in range(rounds):
            trial, res, _ = timed(v, reqs, pressure, seed)
            ms.append(trial_metrics(trial, steady))
            ends.append(res["steps"][-1][1])
        out[v] = {k: round(statistics.median(m[k] for m in ms), 1) for k in ms[0] if k != "peak_mib"}
        out[v]["end_ms"] = round(max(ends), 1)
    return out


def score(kind, t, v):
    # ratio, points and guards of one trace, the rules of the brief. the exactness part is checked apart
    b, x, key = t["baseline"], t[v], KEY[kind]
    ok = x["makespan"] <= 1.25 * b["makespan"]
    if kind == "pressure":
        ok = ok and x["ttft_p95"] <= 1.25 * b["ttft_p95"]
    return {"ratio": round(b[key] / x[key], 3), "guards": ok, "points": round(latency_points(b[key], x[key]) if ok else 0, 2)}



def one(tr):
    reqs, pressure = tr["requests"], tr["kind"] == "pressure"
    row = {"name": tr["name"], "kind": tr["kind"], "release": tr["release"], "requests": len(reqs), "problems": []}
    want = oracle_tokens(TinyExecutor.model, reqs, "cpu")
    for v in NAMES:
        if not same_bits(setting(v)):
            continue  # other bits by design, only their timing is simulated
        try:
            _, res, eng = simulate_engine(W["graph"], reqs, pressure, make_ex=TinyExecutor, **engine_args(v))
        except RuleError as e:
            row["problems"].append(f"{v}: driver: {e}")
            continue
        row["problems"] += [f"{v}: {p}" for p in problems(reqs, res, want)]
        if v == NAMES[0]:
            c = eng.trace.counts
            row.update(hit_tokens=c["prefix_hit_tokens"], full_hits=c["full_hits"],
                       reasons=eng.trace.summary()["reasons"])
            gaps = [b[0] - a[1] for a, b in zip(res["steps"], res["steps"][1:])]
            row["idle_ms"] = round(max(gaps, default=0), 1)  #longest time the driver slept
    try:
        row["times"] = times(reqs, pressure)
    except RuleError as e:
        row["problems"].append(f"timing: {e}")
        return row
    row["score"] = {v: score(tr["kind"], row["times"], v) for v in NAMES}
    return row


def group(rows, v):
    r = sorted(x["score"][v]["ratio"] for x in rows)
    p = [x["score"][v]["points"] for x in rows]
    return {"traces": len(rows), "points_mean": round(statistics.mean(p), 2), "below_2x": sum(a < 2 for a in r),
            "ratio_min": r[0], "ratio_p10": r[len(r) // 10], "ratio_median": r[len(r) // 2],
            "guard_fails": sum(not x["score"][v]["guards"] for x in rows)}



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--seed", type=int, default=1000, help="not the seed of the T4 set, so these are other traces")
    ap.add_argument("--settings", default=SETTINGS)
    ap.add_argument("--bits", default=str(ROOT / "results" / "partb" / "bits_colab.json"))
    ap.add_argument("--chunks", default=str(ROOT / "results" / "sim" / "chunk_times_colab.json"))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "results" / "robustness" / "envelope_sim.json"))
    args = ap.parse_args()

    names = args.settings.split(",")
    files = (args.bits, args.chunks)
    setup(names, *files)
    inputs = load_inputs()
    meas = summary(json.loads((V1_RUN / "practice.json").read_text()), inputs)
    public = {}
    for w in WORKLOADS:
        t = times(inputs[w], w == "pressure", rounds=15)
        public[w] = {v: {k: {"sim": t[v][k], "measured": round(meas[w][V1_NAMES[v]][k]["median"], 1)}
                         for k in ("ttft_p95", "gap_p95", "makespan") if k in t[v]} for v in ("baseline", *names) if v in V1_NAMES}
        for v, ks in public[w].items():
            print(f"public {w:8s} {v:22s} " + "  ".join(
                f"{k} {x['sim']:.0f} vs {x['measured']:.0f} ({100 * (x['sim'] / x['measured'] - 1):+.1f}%)" for k, x in ks.items()))

    worst = worst_traces(args.seed, VOCAB)
    traces = make_traces(args.n, args.seed, VOCAB, eos=0)
    with Pool(args.jobs, setup, (names, *files)) as pool:
        rows = pool.map(one, worst + traces, chunksize=1)

    bad = [f"{r['name']}: {p}" for r in rows for p in r["problems"]]
    good = [r for r in rows[len(worst):] if "score" in r]
    groups = {}
    for v in names:
        g = groups[v] = {}
        for kind in WORKLOADS:
            mine = [r for r in good if r["kind"] == kind]
            g[kind] = {"all": group(mine, v)}
            for name, f in (("release", lambda r: r["release"]),
                            ("requests", lambda r: "up to 8" if r["requests"] <= 8 else "9 to 16" if r["requests"] <= 16 else "17 to 24")):
                for val in sorted({f(r) for r in mine}):
                    g[kind][f"{name} {val}"] = group([r for r in mine if f(r) == val], v)

    limit = {r["name"]: {v: {"end_ms": t["end_ms"], "headroom": round(LIMIT_MS / t["end_ms"], 2)}
                         for v, t in r.get("times", {}).items()} for r in rows[:len(worst)]}
    res = {"costs": COSTS.name, "settings": names, "seed": args.seed, "traces": len(traces), "problems": bad,
           "public_check": public, "worst": limit, "groups": groups, "coverage": coverage(traces), "rows": rows}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res) + "\n", encoding="utf-8")

    for v, g in groups.items():
        for kind, gs in g.items():
            for name, x in gs.items():
                print(f"{v:22s} {kind:8s} {name:18s} {x['traces']:3d} traces  points {x['points_mean']:5.2f}  ratio min {x['ratio_min']:.2f} "
                      f"p10 {x['ratio_p10']:.2f} median {x['ratio_median']:.2f}  below 2x {x['below_2x']:3d}  guard fails {x['guard_fails']}")
    print("worst cases:", json.dumps(limit))
    print("wrote", out)
    print(f"{len(rows)} traces, {len(bad)} problems")
    for p in bad[:20]:
        print("  ", p)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
