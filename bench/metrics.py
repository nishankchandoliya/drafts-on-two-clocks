# metrics from the brief and the scoring rules, computed from one trial record
import math
import statistics

WORKLOADS = ("burst", "pressure")


def p95(xs):
    xs = sorted(xs)
    return xs[math.ceil(0.95 * len(xs)) - 1]  # nearest rank, 1-based index ceil(0.95 n)


def ttfts(trial):
    arr, com = trial["scheduled_arrival_ms"], trial["commit_ms"]
    return {k: com[k][0] - arr[k] for k in com}


def worst_gaps(trial, ids):
    # largest gap between consecutive commits of each stream
    com = trial["commit_ms"]
    return {k: max(b - a for a, b in zip(com[k], com[k][1:])) for k in ids if len(com[k]) > 1}


def trial_metrics(trial, steady_ids=()):
    arr, com = trial["scheduled_arrival_ms"], trial["commit_ms"]
    m = {"ttft_p95": p95(list(ttfts(trial).values())),
         "makespan": max(c[-1] for c in com.values()) - min(arr.values()),  #final commit minus earliest arrival
         "peak_mib": trial["peak_allocated_mib"]}
    if steady_ids:
        m["gap_p95"] = p95(list(worst_gaps(trial, steady_ids).values()))
    return m


def exact_fraction(trial, oracle):
    toks = trial["token_ids"]
    return sum(toks[k] == oracle[k] for k in toks) / len(toks)


def summarize(trials, steady_ids=(), oracle=None):
    # median, min and max of every metric over the trials. exact is the lowest fraction, like the judge
    ms = [trial_metrics(t, steady_ids) for t in trials]
    out = {key: {"median": statistics.median(m[key] for m in ms),
                 "min": min(m[key] for m in ms), "max": max(m[key] for m in ms)} for key in ms[0]}
    if oracle is not None:
        out["exact"] = min(exact_fraction(t, oracle) for t in trials)
    return out


def summary(results, inputs, oracle=None):
    out = {}
    for w in WORKLOADS:
        steady = [r["request_id"] for r in inputs[w] if r.get("steady")] if w == "pressure" else []
        for v, rec in results["workloads"].get(w, {}).items():
            out.setdefault(w, {})[v] = summarize(rec["trials"], steady, oracle)
    return out


def latency_points(base, opt):
    # normalized trace score from the scoring rules, base and opt are median primary metrics in ms
    return 20 * min(1.0, base / (2 * max(0.001, opt)))


def table(summ):
    f = lambda s: f"{s['median']:8.1f} [{s['min']:.1f}, {s['max']:.1f}]"
    lines = [f"{'workload':9s} {'variant':22s} {'exact':>6s}  {'makespan ms':>24s}  {'p95 ttft ms':>24s}"
             f"  {'p95 worst gap ms':>24s}  {'peak MiB':>8s}"]
    for w, per in summ.items():
        for v, s in per.items():
            ex = f"{s['exact']:.3f}" if "exact" in s else "-"
            gap = f(s["gap_p95"]) if "gap_p95" in s else "-"
            lines.append(f"{w:9s} {v:22s} {ex:>6s}  {f(s['makespan']):>24s}  {f(s['ttft_p95']):>24s}"
                         f"  {gap:>24s}  {s['peak_mib']['max']:8.1f}")
    return "\n".join(lines)
