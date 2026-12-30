"""Timeline of a replay from the engine's trace log (no GPU needed)

  python bench/plot_timeline.py results/practice_traces.jsonl --workload pressure --round 0
  python bench/plot_timeline.py results/practice_traces.jsonl --workload burst --round 0 --variants optimized

One row per request: prefill chunks, blocks copied from the prefix cache, decodes and the first token.
Left the whole replay. Right the forwards around the worst gap, each with the reason code of the policy.
On pressure that is the worst gap of the 4 steady streams (the scored one), on burst of all requests

It also prints what is inside that gap next to the counters of the replay and writes
results/figures/timeline_<workload>_<name of the trace file>.png
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
COLOR = {"prefill": "#f47230", "mixed": "#f47230", "decode": "#257de0", "verify": "#257de0", "with": "#257de0", "hit": "#191919",
         "twin": "#008a17"}
LABEL = {"prefill": "prefill chunk", "decode": "decode", "hit": "copied blocks", "twin": "copied output"}


def load(path, workload, variant, rnd):
    fw, summ = [], None
    with open(path) as f:
        for line in f:
            x = json.loads(line)
            if (x["workload"], x["variant"], x["round"]) == (workload, variant, rnd):
                if x["type"] == "forward":
                    fw.append(x)
                elif x["type"] == "summary":
                    summ = x
    if not fw:
        sys.exit(f"no {workload} {variant} round {rnd} in {path}")
    return fw, summ


def worst_gap(fw, steady):
    # the longest wait between two tokens of one stream and the forwards inside it
    last, best = {}, None
    for i, x in enumerate(fw):
        if not x["commit"]:
            continue
        k = x["req"]
        if k in last and (not steady or k in steady):
            gap = x["end"] - fw[last[k]]["end"]
            if best is None or gap > best["gap_ms"]:
                best = {"req": k, "gap_ms": gap, "from": fw[last[k]]["end"], "to": x["end"], "rows": fw[last[k] + 1:i + 1]}
        last[k] = i
    return best

def steady_ids(workload):
    if workload != "pressure":
        return []
    m = json.loads((ROOT / "public-workloads.json").read_text(encoding="utf-8"))
    return [r["request_id"] for r in m["pressure"] if r.get("steady")]


def tell(variant, g, summ):
    # the numbers behind the picture, for the report
    inside = [x for x in g["rows"] if x["kind"] != "with"]
    ms = Counter()
    for x in inside:
        ms[x["kind"]] += x["end"] - x["start"]
    n = Counter((x["kind"], x["reason"]) for x in inside)
    print(f"\n{variant}: worst gap {g['gap_ms']:.1f} ms, stream {g['req']}, from {g['from']:.0f} to {g['to']:.0f} ms, {len(inside)} forwards")
    print("  inside:", ", ".join(f"{c} {k} ({why})" for (k, why), c in n.items()),
          "|", ", ".join(f"{k} {v:.1f} ms" for k, v in ms.items()))
    slow = max(inside, key=lambda x: x["end"] - x["start"])
    print(f"  slowest: {slow['kind']} of {slow['req']}, {slow['end'] - slow['start']:.1f} ms, reason {slow['reason']}")
    print("  whole replay:", summ["forwards"], "reasons", summ["reasons"], "prefix tokens", summ["prefix_hit_tokens"])


def draw(ax, fw, order, lo, hi, text=False):
    seen = set()
    for x in fw:
        if x["end"] < lo or x["start"] > hi:
            continue
        y = order[x["req"]]
        w = max(x["end"] - x["start"], (hi - lo) / 500)  #a very short forward stays visible
        ax.barh(y, w, left=x["start"], height=0.62, color=COLOR[x["kind"]], edgecolor="white", linewidth=0.8 if text else 0)
        if text and x["kind"] != "with":
            ax.text(x["start"] + w / 2, y - 0.42, x["reason"], ha="center", va="bottom", fontsize=6.5, color=INK2, rotation=60,
                    clip_on=True)
        if x["commit"] and x["req"] not in seen and not text:
            ax.plot(x["end"], y, "o", ms=5, mfc="white", mec=INK, mew=1.2, zorder=4)
        if x["commit"]:
            seen.add(x["req"])
    ax.set_xlim(lo, hi)
    ax.set_ylim(len(order) - 0.4, -1.5)  # room for the reason code of the first row
    ax.set_yticks(range(len(order)), list(order), fontsize=8, color=INK)
    ax.tick_params(axis="x", colors=INK2, labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces")
    ap.add_argument("--workload", default="pressure")
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--variants", default="optimized,ablation")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    names = args.variants.split(",")
    data = {v: load(args.traces, args.workload, v, args.round) for v in names}
    steady = steady_ids(args.workload)
    end = max(fw[-1]["end"] for fw, _ in data.values())
    n = len({x["req"] for x in data[names[0]][0]})
    fig, axes = plt.subplots(len(names), 2, figsize=(13, (0.27 * n + 1.1) * len(names)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.5, 1]}, layout="constrained")
    for (left, right), v in zip(axes, names):
        fw, summ = data[v]
        order = {}
        for x in fw:
            order.setdefault(x["req"], len(order))  # in the order they got their first forward
        g = worst_gap(fw, steady)
        tell(v, g, summ)
        draw(left, fw, order, 0, end)
        pad = 0.12 * g["gap_ms"]
        draw(right, fw, order, g["from"] - pad, g["to"] + pad, text=True)
        y = order[g["req"]]
        for ax in (left, right):
            ax.axvspan(g["from"], g["to"], color=INK, alpha=0.07, lw=0)
        right.annotate("", (g["from"], y + 0.45), (g["to"], y + 0.45), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.2))
        left.set_title(f"{v}: whole replay", loc="left", fontsize=10, color=INK)
        right.set_title(f"worst gap: {g['req']} waits {g['gap_ms']:.0f} ms", loc="left", fontsize=10, color=INK)
    for ax in axes[-1]:
        ax.set_xlabel("ms since the replay started", fontsize=8, color=INK2)
    kinds = [k for k in LABEL if any(x["kind"] == k for fw, _ in data.values() for x in fw)]
    marks = [Patch(color=COLOR[k], label=LABEL[k]) for k in kinds]
    marks.append(Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="first token"))
    fig.legend(handles=marks, loc="outside upper right", ncols=len(marks), frameon=False, fontsize=8)

    out = Path(args.out) if args.out else ROOT / "results" / "figures" / f"timeline_{args.workload}_{Path(args.traces).stem.replace('_traces', '')}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
