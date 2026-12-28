"""G sweep and extra ablations on both public traces (one T4)

  python bench/run_ablations.py                                 # runs everything, writes results/ablations/public_<place>.json
  python bench/run_ablations.py --chunks                        # full prefill chunks as graphs, results/ablations/chunks_<place>.json
  python bench/run_ablations.py --engine                        # the submitted engine with one part changed, results/ablations/engine_<place>.json
  python bench/run_ablations.py --plot results/ablations/public_colab.json    # only the figure, no GPU

It is the practice run (bench/run_practice.py: rotating order, every token checked) with more settings:
- one part off: no-graphs (the same decode without graphs), no-prefix, no-sched (the reference order)
- the G sweep: the scheduler of v1 with G at 170, 190, 230 and 260 ms next to its 210
- a gap limit that grows with the running streams: 60 ms + 20 ms per stream, with med
- med: the cost guess is the median of the last 8 forwards instead of the slowest

--chunks: the scheduler and the reference order with and without the chunk graphs, plus the G sweep again
because a full chunk is faster then

--engine: the submitted engine, without graphs (ablation), without the prefix cache, with the scheduler, with
shared output for equal prompts (twins) and with the next forward launched early (pipe). v1 is in it to
compare with the older runs

The figure results/figures/g_sweep_<place>.png shows both clocks for every G and the reference order. The
trace log of all replays is a few MB, so it goes to results/tmp/ (not in git)
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SWEEP = {170: "v1+g170", 190: "v1+g190", 210: "v1", 230: "v1+g230", 260: "v1+g260"}
SETTINGS = ["baseline", *SWEEP.values(), "v1-ablation", "no-sched", "no-prefix", "no-graphs",
            "v1+med", "v1+g180+med", "v1+g60+n20+med"]
CHUNKS = ["baseline", "v1", "no-sched", *(v + "+chunks" for v in [*SWEEP.values(), "no-sched", "v1+g60+n20+med"])]
ENGINE = ["baseline", "optimized", "ablation", "optimized+noprefix", "optimized+sched", "optimized+sched+g190", "v1",
          "optimized+twins", "optimized+pipe", "optimized+pipe+twins"]
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, ORANGE = "#257de0", "#f47230"


def plot(path):
    import matplotlib.pyplot as plt
    text = path.with_name(path.stem + "_meta.json").read_text(encoding="utf-8")
    summ = json.loads(text)["summary"]
    if "v1" not in summ["burst"]:  # in runs from before the submitted setting changed v1 is called optimized
        summ = {w: {re.sub("^optimized", "v1", v): x for v, x in s.items()} for w, s in summ.items()}
    end = "+chunks" if "v1+chunks" in summ["burst"] else ""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, (w, key, name) in zip(axes, (("burst", "ttft_p95", "Burst: p95 time to first token"),
                                         ("pressure", "gap_p95", "Pressure: p95 worst gap"))):
        s = summ[w]
        gs = [g for g, v in SWEEP.items() if v + end in s]
        val = lambda v: s[v if v == "baseline" else v + end][key]
        mid = [val(SWEEP[g])["median"] for g in gs]
        err = [[m - val(SWEEP[g])["min"] for g, m in zip(gs, mid)], [val(SWEEP[g])["max"] - m for g, m in zip(gs, mid)]]
        ax.errorbar(gs, mid, yerr=err, color=BLUE, lw=2, marker="o", ms=6, capsize=3, label="two-clock scheduler")
        ref = val("no-sched")["median"]
        ax.axhline(ref, color=ORANGE, lw=2, label="reference order with the prefix cache")
        full = val("baseline")["median"] / 2
        ax.axhline(full, color=INK2, lw=1.2, ls="--", label="2x faster than the baseline (full points)")
        ax.set_title(name, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("G in ms", fontsize=9, color=INK2)
        ax.set_ylabel("ms, median with min and max", fontsize=9, color=INK2)
        ax.set_xticks(gs)
        ax.set_ylim(0, 1.15 * max([*mid, ref, full, *(val(SWEEP[g])["max"] for g in gs)]))
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False, fontsize=8)
    out = ROOT / "results" / "figures" / f"g_sweep_{path.stem.split('_')[-1]}{'_chunks' if end else ''}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--settings", default=None, help="names from engine/config.py, default: the list above")
    ap.add_argument("--chunks", action="store_true", help="the list for the chunk graphs")
    ap.add_argument("--engine", action="store_true", help="the list for the submitted engine")
    ap.add_argument("--plot", default=None, help="a finished result file, draws the figure and stops")
    args = ap.parse_args()
    if args.plot:
        plot(Path(args.plot))
        return
    from bench import run_practice
    from bench.env_check import where
    kind, names = ("engine", ENGINE) if args.engine else ("chunks", CHUNKS) if args.chunks else ("public", SETTINGS)
    name, names = f"{kind}_{where()}", args.settings or ",".join(names)
    out, log = ROOT / "results" / "ablations" / f"{name}.json", ROOT / "results" / "tmp" / f"{name}_traces.jsonl"
    # the practice command does the rest, it stops here with an error if one token is wrong
    run_practice.main(["--variants", names, "--rounds", str(args.rounds), "--out", str(out), "--traces", str(log)])


if __name__ == "__main__":
    main()
