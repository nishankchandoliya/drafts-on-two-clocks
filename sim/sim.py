"""Simulator: the real driver and the real engine code on a simulated clock

The model is swapped for SimModel. A forward does no math: it moves the clock by the cost
table's time for that forward and returns zero logits. bench/driver.py runs unchanged on that
clock, so release times, the Pressure trigger, the 8 slots and the rule checks are the same
code as on the T4. Per step the driver's own cost is added, per commit argmax + .item()

  python sim/sim.py --costs results/costs/kaggle_costs.json --measured results/runs/baseline_kaggle.json

prints simulated vs measured baseline metrics on both public traces and writes
results/sim/baseline_check_<place>.json

Our own engine runs on the same clock through SimExecutor, which stands in for the executor of
engine/executor.py (simulate_engine). sim/sweep.py uses that to choose the scheduler's G
"""
import argparse
import json
import random
import statistics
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
from engine.core import Engine
from engine.executor import rows_for
from reference.baseline import BaselineEngine
from reference.oracle import CHUNK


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
        self.scale = 1.0  # set per step by Timed when step noise is on

    def __call__(self, input_ids, past_key_values=None, use_cache=True, logits_to_keep=0):
        n = input_ids.shape[1]
        past = getattr(past_key_values, "sim_len", 0)  #kept on the cache object itself, ids of freed objects get reused
        past_key_values.sim_len = past + n
        ms = self.costs.forward(n, past, all_rows=logits_to_keep == 0) * self.scale
        self.calls.append((self.clock.ms, n, past, ms))
        self.clock.add(ms)
        rows = n if logits_to_keep == 0 else 1
        return SimpleNamespace(logits=torch.zeros(1, rows, self.vocab))


class Timed:
    """Wraps an engine and adds what is not a forward: driver cost per step, prompt copy per
    arrival and argmax + .item() before every commit. With noise (a list of measured step
    ratios) every step draws one ratio and all its forwards are scaled by it"""

    def __init__(self, engine, costs, clock, model=None, noise=None, seed=0):
        self.engine, self.costs, self.clock = engine, costs, clock
        self.model, self.noise, self.rng = model, noise, random.Random(seed)

    @property
    def active(self):
        return self.engine.active  #the driver checks the slot count through this

    def step(self, arrivals, emit):
        if self.noise:
            self.model.scale = self.rng.choice(self.noise)
        self.clock.add(self.costs.step_ms + self.costs.admit_ms * len(arrivals))

        def emit2(rid, tok):
            self.clock.add(self.costs.commit_ms)
            emit(rid, tok)
        self.engine.step(arrivals, emit2)

class SimCache:
    # all the engine needs from a cache on the simulated clock is its length
    def __init__(self):
        self.n = 0
        self.layers = []  # kv_mib() reads this, nothing is stored

    def get_seq_length(self):
        return self.n


class SimExecutor:
    """Stands in for our executor: a chunk costs the table's chunk time, a decode the decode
    column the Costs object was made with (decode_path="graph" for the graph decode). Logits are zeros"""

    def __init__(self, costs, clock, vocab=16, hit_ms=1.0):
        self.costs, self.clock = costs, clock
        # one block copy (two cats per layer) is not in the cost table. 1 ms is only a default, the
        # T4 traces have the real time (rows of kind hit) and sim/envelope_sim.py uses that
        self.hit_ms = hit_ms
        self.device = torch.device("cpu")
        self.row = torch.zeros(vocab)
        self.scale = 1.0  # set per step by Timed when step noise is on
        self.calls = []   #(start ms, new tokens, past tokens, ms)

    def new_cache(self):
        return SimCache()

    def run(self, cache, new, ms):
        ms *= self.scale
        self.calls.append((self.clock.ms, new, cache.n, ms))
        self.clock.add(ms)
        cache.n += new
        return self.row

    def prefill(self, cache, ids):
        return self.run(cache, len(ids), self.costs.chunk(len(ids), cache.n))

    def prefill_graph(self, cache, ids):
        n = len(ids)
        if rows_for(n) is None:
            ms = self.costs.chunk(n, cache.n)  # no graphs for this length. self.prefill() here would run the tiny model twice
        else:
            ms = self.costs.full_chunk(cache.n) if n == CHUNK else self.costs.short_chunk(rows_for(n))
        return self.run(cache, n, ms)

    def decode(self, cache, token):
        return self.run(cache, 1, self.costs.decode(cache.n))

    # forwards for several requests, times measured by audit/batch_bits.py
    def shared(self, ms, caches, new):
        ms *= self.scale
        self.calls.append((self.clock.ms, sum(new), caches[0].n, ms))
        self.clock.add(ms)
        for c, k in zip(caches, new):
            c.n += k
        return self.row.expand(len(caches), -1)

    def decode_batch(self, caches, tokens):
        n = len(caches)
        return self.shared(self.costs.shared("batch", kv=sum(c.n for c in caches) // n, n=n), caches, [1] * n)

    def mixed(self, cache, ids, caches, tokens):
        n = len(caches)
        return self.shared(self.costs.shared("mixed", past=cache.n, new=len(ids), n=n), [cache, *caches], [len(ids)] + [1] * n)

    # prefix cache blocks: nothing is stored here, a load only moves the clock by hit_ms
    def block(self, cache, j):
        return None, None

    def load(self, cache, kv):
        self.clock.add(self.hit_ms * self.scale)
        cache.n += 128


def baseline(model):
    return BaselineEngine(model, device="cpu")

def simulate(costs, reqs, pressure, make_engine=baseline, noise=None, seed=0):
    clock = SimClock()
    model = SimModel(costs, clock)
    eng = Timed(make_engine(model), costs, clock, model, noise, seed)
    res = run_replay(eng, reqs, pressure, clock=clock, sleep=clock.sleep)
    trial = {"peak_allocated_mib": 0.0, "token_ids": res["tokens"], "scheduled_arrival_ms": res["sched"],
             "commit_ms": res["commits"]}
    return trial, res, model.calls


def simulate_engine(costs, reqs, pressure, policy, noise=None, seed=0, max_active=8, prefix=None, hit_ms=1.0,
                    make_ex=SimExecutor, chunk_graphs=False, batched=False, mixed=0):
    # our engine core with the given policy (and prefix cache), on the simulated clock
    clock = SimClock()
    ex = make_ex(costs, clock, hit_ms=hit_ms)
    eng = Engine(ex, policy, max_active=max_active, clock=clock, prefix=prefix, chunk_graphs=chunk_graphs,
                 batched=batched, mixed=mixed)
    res = run_replay(Timed(eng, costs, clock, ex, noise, seed), reqs, pressure, clock=clock, sleep=clock.sleep)
    trial = {"peak_allocated_mib": 0.0, "token_ids": res["tokens"], "scheduled_arrival_ms": res["sched"],
             "commit_ms": res["commits"]}
    return trial, res, eng



def step_ratios(costs, reqs, pressure, meta, workload):
    """Measured / simulated time of every step of the baseline, from a run_practice meta file.
    only rounds whose steps line up with the simulated ones (same arrivals and commits per step) count"""
    _, res, _ = simulate(costs, reqs, pressure)
    sim = res["steps"]
    out = []
    for r in meta["replays"]:
        if r["workload"] != workload or r["variant"] != "baseline":
            continue
        if [x[2:] for x in r["steps"]] != [x[2:] for x in sim]:
            continue  # another step sequence occured here, nothing to compare step by step
        out += [(a[1] - a[0]) / (b[1] - b[0]) for a, b in zip(r["steps"], sim)]
    return out


def check(costs, inputs, measured, noise=None, seeds=31):
    """Simulated vs measured medians for the baseline, relative error per metric.
    with noise ({workload: ratios}) each workload runs `seeds` times and the median counts"""
    meas = summary(measured, inputs)
    out = {}
    for w in WORKLOADS:
        steady = [r["request_id"] for r in inputs[w] if r.get("steady")] if w == "pressure" else []
        runs = []
        for seed in range(seeds if noise else 1):
            trial, res, _ = simulate(costs, inputs[w], w == "pressure", noise=noise[w] if noise else None, seed=seed)
            runs.append(trial_metrics(trial, steady))
        out[w] = {}
        for k in ("makespan", "ttft_p95", "gap_p95"):
            if k not in runs[0]:
                continue
            v = statistics.median(x[k] for x in runs)
            m = meas[w]["baseline"][k]["median"]
            out[w][k] = {"sim": round(v, 1), "measured": round(m, 1), "rel_err": round((v - m) / m, 4)}
            if noise:
                out[w][k]["sim_range"] = [round(min(x[k] for x in runs), 1), round(max(x[k] for x in runs), 1)]
        out[w]["steps"] = len(res["steps"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--costs", default=str(ROOT / "results" / "costs" / "kaggle_costs.json"))
    ap.add_argument("--measured", default=str(ROOT / "results" / "runs" / "baseline_kaggle.json"))
    ap.add_argument("--meta", default=None, help="run_practice meta file with step times, default: next to --measured")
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

    # step noise: real steps are not all the median. the ratios of one trace drive the other trace,
    # so the check stays out of sample (burst noise predicts the pressure gap and back)
    meta_path = Path(args.meta) if args.meta else Path(args.measured).with_name(Path(args.measured).stem + "_meta.json")
    if meta_path.exists():
        c = cost_table.Costs(rec)
        meta = json.loads(meta_path.read_text())
        ratios = {w: step_ratios(c, inputs[w], w == "pressure", meta, w) for w in WORKLOADS}
        if all(ratios.values()):
            q = lambda xs, p: round(sorted(xs)[int(p * (len(xs) - 1))], 3)
            res["step_ratios"] = {w: {"steps": len(x), "p5": q(x, 0.05), "p50": q(x, 0.5), "p90": q(x, 0.9),
                                      "p99": q(x, 0.99), "max": q(x, 1.0)} for w, x in ratios.items()}
            res["runs"]["wall_ms_grid_noise"] = check(c, inputs, measured, noise={"burst": ratios["pressure"],
                                                                                  "pressure": ratios["burst"]})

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
