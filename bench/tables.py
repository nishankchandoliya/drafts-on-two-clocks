"""Writes results/tables.md from the raw result files (no GPU needed)

  python bench/tables.py
  python bench/tables.py --main results/ablations/engine_colab.json --out /tmp/tables.md

No number in there is typed by hand. A section whose files are missing is left out
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.metrics import WORKLOADS, latency_points
from bench.plot_timeline import load, steady_ids, worst_gap

RES = ROOT / "results"
KEY = {"burst": "ttft_p95", "pressure": "gap_p95"}
ENVELOPE = ["robustness/envelope_kaggle.json", "partb/traces_kaggle.json", "robustness/engine_colab.json",
            "robustness/engine_colab_seed1.json", "partb/guard_colab.json"]
OLD = ENVELOPE[:2]  # made with the first version, optimized and ablation are called v1 and v1-ablation now


def read(path):
    return json.loads(Path(path).read_text()) if Path(path).is_file() else None

def table(head, rows):
    line = lambda cells: "| " + " | ".join(str(c) for c in cells) + " |"
    return [line(head), line(["---"] * len(head)), *map(line, rows), ""]


def runs(meta, name):
    # one timed run on the public traces: every metric of every setting, median [min, max] over the rounds
    f = lambda s: f"{s['median']:.1f} [{s['min']:.1f}, {s['max']:.1f}]"
    out = [f"`{name}`: {meta['place']}, commit {meta['git_commit'][:7]}, {meta['time_utc']} UTC, {meta['rounds']} rounds, "
           "median [min, max]. exact is the lowest share of right requests of a round", ""]
    rows = []
    for w in WORKLOADS:
        base = meta["summary"][w]["baseline"]
        for v, s in meta["summary"][w].items():
            k = KEY[w]
            ratio = base[k]["median"] / s[k]["median"]
            rows.append([w, f"`{v}`", f"{s['exact']:.3f}", f(s["makespan"]), f(s["ttft_p95"]), f(s["gap_p95"]) if "gap_p95" in s else "",
                         f"{s['peak_mib']['max']:.0f}", f"{ratio:.2f}x", f"{latency_points(base[k]['median'], s[k]['median']):.2f}"])
    return out + table(["trace", "setting", "exact", "makespan ms", "p95 TTFT ms", "p95 worst gap ms", "peak MiB", "scored ratio", "points"], rows)


def inside(traces, variants, rounds):
    # what fills the worst gap of the steady streams and how long the forwards take
    rows, steady = [], steady_ids("pressure")
    for v in variants:
        for r in range(rounds):
            fw, _ = load(traces, "pressure", v, r)
            g = worst_gap(fw, steady)
            took = lambda xs, kind: [x["end"] - x["start"] for x in xs if x["kind"] == kind]
            mid = lambda xs: f"{statistics.median(xs):.1f}"
            rows.append([f"`{v}`", r, g["req"], f"{g['gap_ms']:.1f}", len(took(g["rows"], "decode")), len(took(g["rows"], "prefill")),
                         f"{max(took(g['rows'], 'prefill'), default=0):.1f}", mid(took(fw, "decode")), mid(took(fw, "prefill"))])
    return table(["setting", "round", "stream", "worst gap ms", "decodes in it", "chunks in it", "slowest chunk in it ms",
                  "median decode ms", "median chunk ms"], rows)


def envelope(names):
    rows = []
    for name in names:
        rec = read(RES / name)
        if rec is None or "summary" not in rec:
            continue
        s = rec["summary"]
        for v, x in s.items():
            if isinstance(x, dict) and "points" in x:
                if name in OLD:
                    v = v.replace("optimized", "v1").replace("ablation", "v1-ablation")
                rows.append([f"`{name}`", rec["git_commit"][:7], f"`{v}`", s["traces"], x["wrong_requests"], x["traces_with_problems"],
                             *(f"{x['points'][k]:.2f}" for k in ("burst", "pressure", "total"))])
    return table(["file", "commit", "setting", "traces", "wrong requests", "traces with a broken rule", "Burst points", "Pressure points",
                  "of 70"], rows)


def guarded(rec):
    # how often the guard fires, what a replay costs and how good the draft tokens are
    rows, tokens = [], sum(r["output_tokens"] for r in rec["rows"])
    for v, s in rec["summary"].items():
        if not isinstance(s, dict) or not ("guard_events" in s or "drafted" in s):
            continue
        n = s.get("guard_events")
        rows.append([f"`{v}`", s["wrong_requests"], "" if n is None else n, "" if n is None else f"{1000 * n / tokens:.1f}",
                     f"{s['replay_forwards'] / n:.1f}" if n else "", s.get("drafted", ""),
                     f"{s['accepted'] / s['drafted']:.0%}" if s.get("drafted") else ""])
    return table(["setting", "wrong requests", "guard events", "events per 1,000 tokens", "forwards per replay", "draft tokens",
                  "accepted"], rows)


def drafts(rec):
    # the same draft tokens by the kind of prompt they were made for
    rows = []
    for v in rec["rows"][0]["variants"]:
        total = {}
        for r in rec["rows"]:
            for kind, xs in r["variants"][v].get("drafts", {}).items():
                total[kind] = [a + b for a, b in zip(total.get(kind, (0, 0, 0)), xs)]
        rows += [[f"`{v}`", kind, n, k, f"{good / k:.0%}", f"{1 + good / n:.2f}"] for kind, (n, k, good) in sorted(total.items())]
    return table(["setting", "prompt", "checks", "draft tokens", "accepted", "tokens per check"], rows)


def chunks(place):
    # wall time of a full chunk by the tokens before it and of the short ones by their rows
    rec = read(RES / f"chunk_bitwise_{place}.json")
    if rec is None:
        return []
    row = lambda name, t: [place, name, f"{t['model']['p50']:.1f}", f"{t['graph']['p50']:.1f}", t["graph"]["n"]]
    return ([row(f"128 tokens, {past} before", t) for past, t in rec["wall_ms"].items()]
            + [row(f"short, {r} rows", t) for r, t in rec.get("short_wall_ms", {}).items()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default=str(RES / "practice.json"))
    ap.add_argument("--out", default=str(RES / "tables.md"))
    args = ap.parse_args()

    out = ["# Result tables", "", "Made by `python bench/tables.py` from the raw files in `results/`", ""]
    main_file = Path(args.main)
    meta = read(main_file.with_name(main_file.stem + "_meta.json"))
    out += ["## Practice run", "", *runs(meta, main_file.name)]
    log = main_file.with_name(main_file.stem + "_traces.jsonl")
    log = log if log.is_file() else RES / "tmp" / log.name  #the big ones are not in git
    if log.is_file():
        out += ["## Inside the worst gap on Pressure", "",
                "Times from the engine's log. A chunk in the middle of a prompt is only queued, so with graphs its time is shorter than "
                "what the GPU needs for it and the next decode waits longer", "",
                *inside(log, [v for v in ("optimized", "ablation") if v in meta["variants"]], meta["rounds"])]

    meta = read(RES / "ablations" / "engine_colab_meta.json")
    if meta and main_file.stem != "engine_colab":
        out += ["## One part changed at a time", "", *runs(meta, "ablations/engine_colab.json")]

    rows = chunks("colab") + chunks("kaggle")
    if rows:
        out += ["## A prefill chunk through the model and as graphs", "", "p50 wall time in ms (`chunk_bitwise_<place>.json`)", "",
                *table(["place", "chunk", "model", "graphs", "chunks"], rows)]
    costs = {p: read(RES / "costs" / f"{p}_costs.json") for p in ("colab", "kaggle")}
    rows = [[p, x["kv"], *(f"{ms:.1f}" for ms in (x["wall_ms"], y["wall_ms"], z["wall_ms"], z["gpu_ms"]))] for p, c in costs.items() if c and "decode_paths" in c
            for x, y, z in zip(*(c["decode_paths"][k] for k in ("model", "lean", "graph")))]
    if rows:
        out += ["## One decode by the length of its KV", "", "median wall time in ms (`costs/<place>_costs.json`), the last column is the GPU time without launch gaps", "",
                *table(["place", "KV tokens", "model", "lean", "graphs", "graphs, GPU only"], rows)]

    out += ["## Generated traces on a T4", "", "Means over the traces. A trace with a wrong token gets no points for speed", "", *envelope(ENVELOPE)]
    rec = read(RES / "partb" / "guard_colab.json")
    if rec:
        out += ["## The guard and the draft tokens", "", "`partb/guard_colab.json`", "", *guarded(rec)]
    rec = read(RES / "partb" / "drafts_colab.json")
    if rec:
        out += ["## Draft tokens by the kind of prompt", "", "`partb/drafts_colab.json`, without the guard. A check is one forward over the last token and its draft tokens", "", *drafts(rec)]
    audit = read(RES / "audit_colab.json")
    if audit:
        out += ["## Numerics audit", "", "Colab T4 (`audit_colab.json`)", "",
                *table(["test", "same bits", "result"], [[t, {True: "yes", False: "no"}.get(audit[t]["pass"], "-"), audit[t]["summary"]]
                                                         for t in sorted((k for k in audit if k[0] == "T"), key=lambda k: int(k[1:]))])]
    Path(args.out).write_text("\n".join(out).rstrip() + "\n", encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
