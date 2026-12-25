"""Simulator v0: the real driver and the real engine code on a simulated clock

The model is swapped for SimModel. A forward does no math: it moves the clock by the cost
table's time for that forward and returns zero logits. bench/driver.py runs unchanged on that
clock, so release times, the Pressure trigger, the 8 slots and the rule checks are the same
code as on the T4. Per step the driver's own cost is added, per commit argmax + .item()

  python sim/sim.py --costs results/costs/kaggle_costs.json --measured results/runs/baseline_kaggle.json

prints simulated vs measured baseline metrics on both public traces and writes
results/sim/baseline_check_<place>.json
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from transformers import Qwen2Config

from bench.driver import run_replay
from bench.metrics import WORKLOADS, summary, trial_metrics
from engine import costs as cost_table
from reference.baseline import BaselineEngine


class SimClock:
    def __init__(self):
        self.ms = 0.0

    def __call__(self):
        return self.ms / 1000  # seconds, like time.monotonic

    def sleep(self, s):
        self.ms += s * 1000

    def add(self, ms):
        self.ms += ms


class SimModel:
    """Stands in for the target model: same call, no math, only time"""

    def __init__(self, costs, clock, vocab=16):
        self.costs, self.clock, self.vocab = costs, clock, vocab
        self.config = Qwen2Config(vocab_size=vocab, hidden_size=8, intermediate_size=8, num_hidden_layers=1,
                                  num_attention_heads=2, num_key_value_heads=1)
        self.calls = []   # (start ms, new tokens, past tokens, ms)

    def __call__(self, input_ids, past_key_values=None, use_cache=True, logits_to_keep=0):
        n = input_ids.shape[1]
        past = getattr(past_key_values, "sim_len", 0)  #kept on the cache object itself, ids of freed objects get reused
        past_key_values.sim_len = past + n
        ms = self.costs.forward(n, past, all_rows=logits_to_keep == 0)
        self.calls.append((self.clock.ms, n, past, ms))
        self.clock.add(ms)
        rows = n if logits_to_keep == 0 else 1
        return SimpleNamespace(logits=torch.zeros(1, rows, self.vocab))


class Timed:
    """Wraps an engine and adds what is not a forward: driver cost per step, prompt copy per
    arrival and argmax + .item() before every commit"""

    def __init__(self, engine, costs, clock):
        self.engine, self.costs, self.clock = engine, costs, clock

    @property
    def active(self):
        return self.engine.active  #the driver checks the slot count through this

    def step(self, arrivals, emit):
        self.clock.add(self.costs.step_ms + self.costs.admit_ms * len(arrivals))

        def emit2(rid, tok):
            self.clock.add(self.costs.commit_ms)
            emit(rid, tok)
        self.engine.step(arrivals, emit2)

def baseline(model):
    return BaselineEngine(model, device="cpu")

def simulate(costs, reqs, pressure, make_engine=baseline):
    clock = SimClock()
    model = SimModel(costs, clock)
    res = run_replay(Timed(make_engine(model), costs, clock), reqs, pressure, clock=clock, sleep=clock.sleep)
    trial = {"peak_allocated_mib": 0.0, "token_ids": res["tokens"], "scheduled_arrival_ms": res["sched"],
             "commit_ms": res["commits"]}
    return trial, res, model.calls


def check(costs, inputs, measured):
    """Simulated vs measured medians for the baseline, relative error per metric"""
    meas = summary(measured, inputs)
    out = {}
    for w in WORKLOADS:
        steady = [r["request_id"] for r in inputs[w] if r.get("steady")] if w == "pressure" else []
        trial, res, _ = simulate(costs, inputs[w], w == "pressure")
        sim = trial_metrics(trial, steady)
        out[w] = {}
        for k in ("makespan", "ttft_p95", "gap_p95"):
            if k not in sim:
                continue
            m = meas[w]["baseline"][k]["median"]
            out[w][k] = {"sim": round(sim[k], 1), "measured": round(m, 1), "rel_err": round((sim[k] - m) / m, 4)}
        out[w]["steps"] = len(res["steps"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--costs", default=str(ROOT / "results" / "costs" / "kaggle_costs.json"))
    ap.add_argument("--measured", default=str(ROOT / "results" / "runs" / "baseline_kaggle.json"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from bench.env_check import load_inputs
    inputs = load_inputs()
    rec = json.loads(Path(args.costs).read_text())
    measured = json.loads(Path(args.measured).read_text())

    res = {"costs": Path(args.costs).name, "measured": Path(args.measured).name, "runs": {}}
    # wall = what eager forwards cost now. gpu = the same forwards with the launch gaps gone,
    # a rough look at what removing cpu overhead (cuda graphs) could give. its a model, not a run
    # decode_gpu = only decodes lose their launch gaps (what graph decode alone could give), chunks stay eager
    for name, use, how, dec in (("wall_ms_grid", "wall_ms", "grid", None), ("wall_ms_fit", "wall_ms", "fit", None),
                                ("gpu_ms_grid", "gpu_ms", "grid", None), ("decode_gpu_grid", "wall_ms", "grid", "gpu_ms")):
        try:
            c = cost_table.Costs(rec, use, how, decode_use=dec)
        except KeyError:
            continue  # no gpu_ms on a cpu dry run
        res["runs"][name] = check(c, inputs, measured)
    res["fits"] = cost_table.Costs(rec).fits

    out = Path(args.out) if args.out else ROOT / "results" / "sim" / f"baseline_check_{rec['place']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    for name, r in res["runs"].items():
        print(name)
        for w, ms in r.items():
            for k, v in ms.items():
                if k != "steps":
                    print(f"  {w:8s} {k:9s} sim {v['sim']:9.1f}  measured {v['measured']:9.1f}  err {100 * v['rel_err']:+6.1f}%")
    print("wrote", out)


if __name__ == "__main__":
    main()
