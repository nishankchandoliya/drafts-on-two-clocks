"""G sweep for the two-clock scheduler, on the simulated clock

  python sim/sweep.py
  python sim/sweep.py --costs results/costs/colab_costs.json --decode-from results/costs/kaggle_costs.json --baseline results/runs/baseline_colab.json

Every point runs our engine (simulate_engine in sim/sim.py) on both public traces: TwoClockPolicy at
each G of the grid and the baseline order (the ablation), each with and without the prefix cache.
A point runs --seeds times with forward noise, the measured / table time of every forward in the
ablation traces from the T4. each trace gets the noise of the other trace, so it stays out of sample

ratio = measured baseline median / simulated median, the same ratio the score uses (full points at 2x).
G is picked on the optimized setup (prefix cache on) by the worst seed: the G whose lower worst ratio of
the two traces is highest, the lower median ratio breaks ties

With --chunks (the result file of audit/lean_bitwise.py --chunks) full chunks cost what they take as graphs

Chunks and the driver costs come from --costs. Decodes take the graph path of --decode-from (default
--costs). colab has no graph timings yet, so for colab the kaggle graph decode is borrowed: its gpu bound
and both places have the same gpu, but it stays a guess until a colab run measures it
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.env_check import load_inputs
from bench.metrics import WORKLOADS, latency_points, summary, trial_metrics
from engine.costs import Costs
from engine.kvcache import PrefixCache
from engine.policy import BaselineOrderPolicy, TwoClockPolicy
from sim.sim import simulate_engine

KEY = {"burst": "ttft_p95", "pressure": "gap_p95"}  # the scored metric of each trace
GRID = [100, 120, 140, 150, 160, 170, 180, 190, 200, 210, 220, 230, 240, 260, 280, 300]


def load_costs(path, decode_from=None):
    rec = json.loads(Path(path).read_text())
    if decode_from:
        rec = dict(rec, decode_paths=json.loads(Path(decode_from).read_text())["decode_paths"])
    return Costs(rec, decode_path="graph"), rec["place"]


def forward_noise(traces, costs):
    #measured / table time of each forward, per workload
    out = {w: [] for w in WORKLOADS}
    with open(traces) as f:
        for line in f:
            x = json.loads(line)
            if x["type"] == "forward" and x["kind"] in ("prefill", "decode"):
                out[x["workload"]].append((x["end"] - x["start"]) / costs.forward(x["new"], x["kv"] - x["new"]))
    return out


def run_point(costs, inputs, make_policy, prefix, noise, seeds):
    vals = {}
    for w in WORKLOADS:
        steady = [r["request_id"] for r in inputs[w] if r.get("steady")] if w == "pressure" else []
        other = noise["pressure" if w == "burst" else "burst"]
        vals[w] = []
        for seed in range(seeds):
            trial, _, _ = simulate_engine(costs, inputs[w], w == "pressure", make_policy(), noise=other, seed=seed,
                                          prefix=PrefixCache() if prefix else None, chunk_graphs="chunk_graphs" in costs.rec)
            vals[w].append(trial_metrics(trial, steady)[KEY[w]])
    return vals


def describe(vals, base):
    med = statistics.median(vals)
    return {"median_ms": round(med, 1), "range_ms": [round(min(vals), 1), round(max(vals), 1)],
            "ratio": round(base / med, 3), "worst_ratio": round(base / max(vals), 3),
            "points": round(latency_points(base, med), 2)}



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--costs", default=str(ROOT / "results" / "costs" / "kaggle_costs.json"))
    ap.add_argument("--decode-from", default=None, help="cost table whose graph decode path is used, default --costs")
    ap.add_argument("--baseline", default=str(ROOT / "results" / "runs" / "ablation_kaggle.json"),
                    help="run_practice result file with the measured baseline")
    ap.add_argument("--traces", default=str(ROOT / "results" / "runs" / "ablation_kaggle_traces.jsonl"))
    ap.add_argument("--traces-costs", default=str(ROOT / "results" / "costs" / "kaggle_costs.json"),
                    help="cost table of the place the traces come from")
    ap.add_argument("--chunks", default=None, help="measured times of full chunks as graphs, they are on then")
    ap.add_argument("--grid", default=",".join(map(str, GRID)), help="G values in ms")
    ap.add_argument("--seeds", type=int, default=15)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    inputs = load_inputs()
    costs, place = load_costs(args.costs, args.decode_from)
    if args.chunks:
        costs.rec["chunk_graphs"] = json.loads(Path(args.chunks).read_text())["costs"]
    meas = summary(json.loads(Path(args.baseline).read_text()), inputs)
    base = {w: meas[w]["baseline"][KEY[w]]["median"] for w in WORKLOADS}
    noise = forward_noise(args.traces, load_costs(args.traces_costs)[0])
    grid = [float(g) for g in args.grid.split(",")]

    points = []
    for prefix in (True, False):
        setups = [("baseline-order", None, BaselineOrderPolicy)]
        setups += [("two-clock", g, (lambda g=g: TwoClockPolicy(g))) for g in grid]
        for name, g, make in setups:
            vals = run_point(costs, inputs, make, prefix, noise, args.seeds)
            p = {"policy": name, "G": g, "prefix": prefix}
            p.update({w: describe(vals[w], base[w]) for w in WORKLOADS})
            points.append(p)
            print(f"{name:15s} G {str(g):6s} prefix {str(prefix):5s}  burst {p['burst']['ratio']:.2f}x "
                  f"(worst {p['burst']['worst_ratio']:.2f})  pressure {p['pressure']['ratio']:.2f}x "
                  f"(worst {p['pressure']['worst_ratio']:.2f})", flush=True)

    # the pick: optimized setup only, worst seed first
    opt = [p for p in points if p["policy"] == "two-clock" and p["prefix"]]
    best = max(opt, key=lambda p: (min(p[w]["worst_ratio"] for w in WORKLOADS), min(p[w]["ratio"] for w in WORKLOADS)))
    res = {"costs": Path(args.costs).name, "decode_from": Path(args.decode_from or args.costs).name,
           "decode_path": "graph", "chunk_graphs": args.chunks and Path(args.chunks).name, "baseline": {"file": Path(args.baseline).name, **base},
           "traces": Path(args.traces).name, "seeds": args.seeds,
           "noise": {w: {"forwards": len(x), "p50": round(statistics.median(x), 3), "max": round(max(x), 3)}
                     for w, x in noise.items()},
           "points": points,
           "pick": {"G": best["G"], "rule": "two-clock with the prefix cache, highest lower worst ratio of the two traces",
                    "burst": best["burst"], "pressure": best["pressure"]}}
    out = Path(args.out) if args.out else ROOT / "results" / "sim" / f"sweep_{place}{'_chunks' if args.chunks else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print("pick G", best["G"], "burst", best["burst"]["ratio"], "pressure", best["pressure"]["ratio"])
    print("wrote", out)


if __name__ == "__main__":
    main()
