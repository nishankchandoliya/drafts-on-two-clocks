"""Figures and the flip risk table from an audit file (no GPU needed)

  python audit/plots.py results/audit_kaggle.json

Writes results/figures/margin_hist_<place>.png, results/figures/chunk_size_cost_<place>.png
and results/flip_risk_<place>.json, then prints the table
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.env_check import load_inputs

INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, ORANGE = "#257de0", "#f47230"


def trace_rows(inputs):
    # rows that pick a token in each public trace: the first row comes from prefill, the rest from decodes
    out = {}
    for w in ("burst", "pressure"):
        first = len(inputs[w])
        out[w] = {"first": first, "decode": sum(r["output_tokens"] for r in inputs[w]) - first}
    return out


def mechanisms(rec):
    """(name, test, logits drift, rows that differ / compared, flips seen, which rows it touches)"""
    out = []
    t = rec.get("T2")
    if t:
        f = t["final_chunks"]
        out.append(("lm_head on the last row only", "T2", f["max_abs"], f"{f['unequal']}/{f['compared']}",
                    len(t["first_token_flips"]), "first"))
    t = rec.get("T6")
    if t and "end_to_end" in t:
        e = t["end_to_end"]
        out.append(("batched decode, 2 to 8 rows", "T6", e["max_abs"], f"{e['unequal']}/{e['compared']}",
                    t["end_to_end_flips"], "decode"))
    t = rec.get("T7")
    if t and "end_to_end_decode" in t:
        a, b = t["end_to_end_chunk"], t["end_to_end_decode"]
        out.append(("chunk + decodes in one step", "T7", max(a["max_abs"], b["max_abs"]),
                    f"{a['unequal'] + b['unequal']}/{a['compared'] + b['compared']}", t["end_to_end_flips"], "all"))
    t = rec.get("T8")
    if t and "first_token_logits" in t:
        for s, f in t["first_token_logits"].items():
            d = t["decode_logits_after"][s]
            out.append((f"prefill chunk of {s}", "T8", max(f["max_abs"], d["max_abs"]),
                        f"{f['unequal'] + d['unequal']}/{f['compared'] + d['compared']}", t["flips"][s], "all"))
    t = rec.get("T9")
    if t and "by_k" in t:
        out.append(("verify k + 1 tokens in one forward", "T9", max(x["max_abs"] for x in t["by_k"].values()),
                    f"{sum(x['unequal'] for x in t['by_k'].values())}/{sum(x['compared'] for x in t['by_k'].values())}",
                    sum(t["flips"].values()), "decode"))
    return out


def risk(rec, inputs):
    """Per row flip chance p = share of oracle rows whose top1 - top2 margin is at most 2 * drift
    (both logits may move by the drift, in opposite ways). q = (1 - p) ** rows, per trace.
    This assumes rows are independant and that hidden traces look like the public ones"""
    rows = rec["T10"]["margins"]
    marg = {"first": [x[2] for x in rows if x[1] == 0], "decode": [x[2] for x in rows if x[1] > 0]}
    marg["all"] = marg["first"] + marg["decode"]
    n = trace_rows(inputs)
    table = []
    for name, test, d, diff, flips, kind in mechanisms(rec):
        ms = marg[kind]
        p = sum(1 for m in ms if m <= 2 * d) / len(ms) if d > 0 else 0.0
        q = {}
        for w, c in n.items():
            k = c["first"] + c["decode"] if kind == "all" else c[kind]
            q[w] = (1 - p) ** k
        exact = diff.startswith("0/")
        table.append({"mechanism": name, "test": test, "rows_differ": diff, "max_drift": d, "flips_seen": flips,
                      "rows": kind, "p_row": p, "q_burst": q["burst"], "q_pressure": q["pressure"],
                      "class": ("V" if test == "T6" else "E") if exact else "G"})
    return table



def pyplot():
    # matplotlib only for the figures, so the risk table (and its test) runs without it
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def margin_figure(rec, drifts, path):
    plt = pyplot()
    rows = rec["T10"]["margins"]
    m = [x[2] for x in rows if x[2] > 0]
    ties = len(rows) - len(m)
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    lo, hi = min(m), max(m)
    bins = [lo * (hi / lo) ** (i / 40) for i in range(41)]
    ax.hist(m, bins=bins, color=BLUE, edgecolor="white", linewidth=1)
    ax.set_xscale("log")
    # one dashed line per distinct 2 * drift, the names that share it go in one label along the line
    top = ax.get_ylim()[1]
    for x, names in sorted(drifts.items()):
        ax.axvline(x, color=INK2, linestyle="--", linewidth=1)
        ax.text(x * 1.04, top * 0.97, ", ".join(names), color=INK2, fontsize=7, rotation=90, va="top", ha="left")
    ax.set_xlabel("top1 - top2 logit margin at each row that picks a token (log scale)", color=INK)
    ax.set_ylabel("rows", color=INK)
    title = f"Oracle margins, {len(rows)} rows"
    if ties:
        title += f" ({ties} exact ties not shown)"
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chunk_figure(rec, path):
    plt = pyplot()
    t = rec["T8"]["timing"]
    sizes = sorted(int(s) for s in t)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8), dpi=150)
    for ax, key, label in ((axs[0], "total_ms", "whole prompt (ms)"), (axs[1], "per_chunk_ms", "one chunk (ms)")):
        ends = {}
        for mode, color in (("body", BLUE), ("plain", ORANGE)):
            ys = [t[str(s)][mode][key] for s in sizes]
            ax.plot(sizes, ys, color=color, linewidth=2, marker="o", markersize=4, label=mode)
            ends[mode] = ys[-1]
        ax.set_ylim(bottom=0)
        #labels at the line ends, pushed apart when the two ends are close
        gap = (ends["plain"] - ends["body"]) / ax.get_ylim()[1]
        push = 0 if abs(gap) > 0.05 else 6
        for mode, dy in (("body", -push if gap >= 0 else push), ("plain", push if gap >= 0 else -push)):
            ax.annotate(mode, (sizes[-1], ends[mode]), xytext=(6, dy), textcoords="offset points",
                        color=INK2, fontsize=8, va="center")
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes)
        ax.set_xticklabels([str(s) for s in sizes])
        ax.set_xlabel("chunk size (tokens)", color=INK)
        ax.set_ylabel(label, color=INK)
        style(ax)
    axs[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle(f"Prefill of the {rec['T8'].get('timing_prompt')} prompt: body = logits for the last row, "
                 "plain = all rows", color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def style(ax):
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results" / "audit_kaggle.json")
    rec = json.loads(path.read_text())
    place = rec["environment"]["place"]
    figs = ROOT / "results" / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    table = risk(rec, load_inputs()) if "T10" in rec else []
    drifts = {}
    for row in table:
        if row["max_drift"] > 0 and row["test"] != "T8":
            drifts.setdefault(2 * row["max_drift"], []).append(row["test"])
    d8 = [r["max_drift"] for r in table if r["test"] == "T8" and r["max_drift"] > 0]
    if d8:  # the chunk sizes get one line, at the largest drift
        drifts.setdefault(2 * max(d8), []).append("T8")
    if "T10" in rec:
        margin_figure(rec, drifts, figs / f"margin_hist_{place}.png")
    if isinstance(rec.get("T8", {}).get("timing"), dict):
        chunk_figure(rec, figs / f"chunk_size_cost_{place}.png")
    out = ROOT / "results" / f"flip_risk_{place}.json"
    out.write_text(json.dumps({"from": path.name, "table": table}, indent=1) + "\n")

    print(f"{'mechanism':36s} {'test':4s} {'differ':>9s} {'drift':>9s} {'flips':>5s} {'p row':>8s} {'q burst':>8s} {'q press':>8s} class")
    for r in table:
        print(f"{r['mechanism']:36s} {r['test']:4s} {r['rows_differ']:>9s} {r['max_drift']:9.4g} {r['flips_seen']:5d} "
              f"{r['p_row']:8.4f} {r['q_burst']:8.4f} {r['q_pressure']:8.4f} {r['class']}")
    print("wrote", out)


if __name__ == "__main__":
    main()
