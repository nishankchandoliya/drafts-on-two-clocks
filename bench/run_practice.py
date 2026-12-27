"""The practice command: times the variants on both public traces (one T4)

  python bench/run_practice.py                      # all variants, writes results/practice.json
  python bench/run_practice.py --variants baseline --out results/runs/baseline_kaggle.json
  python bench/run_practice.py --variants optimized,no-prefix,no-sched,ablation --rounds 1 --out results/runs/switches_kaggle.json

- the model is loaded once. in each of the 3 rounds the variants run in a rotating
  order on each workload, so heat and clock drops do not favour one of them
- before every timed replay: warmup on a fresh engine, then the peak memory counter
  is reset and a new fresh engine runs the timed replay
- gpu clocks and temperature are read before and after each replay, outside the timed part
- after all replays every token is checked against the oracle, before any timing is shown

Extra details (gpu clocks, step times, delivery times, oracle tokens) go to a seperate
file, <out>_meta.json. Engines with a trace log (ours, not the baseline) also get their
forwards written as JSON lines to <out>_traces.jsonl, one block per replay
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from bench.driver import run_replay, warmup
from bench.env_check import TARGET, TARGET_REVISION, load_inputs, where
from bench.metrics import WORKLOADS, latency_points, summary, table
from bench.validate import VARIANTS, load_oracle, validate
from reference.baseline import BaselineEngine
from reference.oracle import oracle_tokens


def gpu_state():
    # sm and memory clock, temperature and power of the gpu we run on
    if not torch.cuda.is_available():
        return None
    idx = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    idx = idx if idx.isdigit() else "0"  # nvidia-smi ignores CUDA_VISIBLE_DEVICES, so pick the index by hand
    q = "clocks.sm,clocks.mem,temperature.gpu,power.draw,pci.bus_id"
    try:
        out = subprocess.run(["nvidia-smi", "-i", idx, f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        return dict(zip(["sm_mhz", "mem_mhz", "temp_c", "power_w", "pci_bus"], [x.strip() for x in out.split(",")]))
    except Exception as e:
        return {"error": str(e)}


def make_factories(ctx, variants):
    import submission
    f = {}
    for v in variants:
        if v == "baseline":
            f[v] = lambda: BaselineEngine(ctx.target, ctx.device, ctx.max_active)
        elif v in submission.VARIANTS:
            f[v] = lambda v=v: submission.make_engine(ctx, v)
        else:  # other switches (engine/config.py), only for our own checks
            f[v] = lambda v=v, s=submission.setting(v): submission.build(ctx, **s)
    return f


def to_trial(res, peak_mib):
    # one trial in the schema from the brief, times in ms from replay start
    return {"peak_allocated_mib": round(peak_mib, 2),
            "token_ids": res["tokens"],
            "scheduled_arrival_ms": {k: round(v, 3) for k, v in res["sched"].items()},
            "commit_ms": {k: [round(t, 3) for t in c] for k, c in res["commits"].items()}}



def timed_replay(factory, reqs, pressure, vocab=None):
    on_gpu = torch.cuda.is_available()
    warmup(factory, vocab=vocab)
    gc.collect()
    before = gpu_state()
    if on_gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()  # after warmup, before the fresh replay
    eng = factory()
    res = run_replay(eng, reqs, pressure, vocab=vocab)
    peak = torch.cuda.max_memory_allocated() / 2**20 if on_gpu else 0.0
    res["trace"] = getattr(eng, "trace", None)  # keep the trace (rows and counters only), the engine and its KV go
    del eng
    return res, peak, before, gpu_state()


def run_all(factories, data, rounds=3, vocab=None, log=print, traces=None):
    # traces: a list that gets the trace records of every replay, tagged with workload, variant and round
    names = list(factories)
    results = {w: {v: {"trials": []} for v in names} for w in WORKLOADS}
    meta = []
    for rnd in range(rounds):
        for w in WORKLOADS:
            k = rnd * len(names) // rounds
            for v in names[k:] + names[:k]:  #rotate the order every round
                res, peak, before, after = timed_replay(factories[v], data[w], w == "pressure", vocab)
                results[w][v]["trials"].append(to_trial(res, peak))
                meta.append({"round": rnd, "workload": w, "variant": v, "gpu_before": before, "gpu_after": after,
                             "trigger_ms": res["trigger_ms"],
                             "delivered_ms": {r: round(t, 3) for r, t in res["delivered"].items()},
                             "steps": [[round(a, 3), round(b, 3), n, c] for a, b, n, c in res["steps"]]})
                if traces is not None and res["trace"] is not None:
                    traces += res["trace"].records(res["t0"], workload=w, variant=v, round=rnd)
                log(f"round {rnd + 1}/{rounds}  {w:8s} {v:9s} {len(res['steps'])} steps")
    return results, meta


def ratios(summ):
    # baseline / variant on the scored metric of each trace (medians) and the points that gives
    key = {"burst": "ttft_p95", "pressure": "gap_p95"}
    lines = []
    for w, k in key.items():
        base = summ[w]["baseline"][k]["median"]
        for v, s in summ[w].items():
            if v != "baseline":
                lines.append(f"{w:9s} {v:22s} {k} {base / s[k]['median']:5.2f}x  points {latency_points(base, s[k]['median']):5.2f} of 20")
    return "\n".join(lines)


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:
        return None



def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "results" / "practice.json"))
    ap.add_argument("--oracle", default=None, help="json with oracle tokens. by default the oracle runs here after the replays")
    ap.add_argument("--traces", default=None, help="json lines file for the engine traces, default <out>_traces.jsonl")
    args = ap.parse_args(argv)
    variants = args.variants.split(",")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    import transformers
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16)
    model = model.to("cuda").eval()
    ctx = SimpleNamespace(target=model, device="cuda", eos_id=model.config.eos_token_id, max_active=8)
    data = load_inputs()
    vocab = model.config.vocab_size

    t0 = time.perf_counter()
    traces = []
    results, meta = run_all(make_factories(ctx, variants), data, args.rounds, vocab, traces=traces)
    run_s = time.perf_counter() - t0
    rec = {"environment": {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                           "transformers": transformers.__version__, "target_revision": TARGET_REVISION},
           "workloads": results}

    # tokens first, timings after
    if args.oracle:
        oracle = load_oracle(args.oracle)
    else:
        oracle = oracle_tokens(model, data["burst"] + data["pressure"], "cuda")
    probs = validate(rec, data, oracle, variants, args.rounds)
    summ = summary(rec, data, oracle)

    out.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    extra = {"place": where(), "git_commit": git_commit(), "time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
             "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
             "torch_pci_bus": torch.cuda.get_device_properties(0).pci_bus_id, "cpu_count": os.cpu_count(),
             "variants": variants, "rounds": args.rounds, "run_s": round(run_s, 1),
             "oracle_from": args.oracle or "computed in this run",
             "problems": probs, "summary": summ, "replays": meta, "oracle": oracle}
    meta_path = out.with_name(out.stem + "_meta.json")
    meta_path.write_text(json.dumps(extra) + "\n", encoding="utf-8")
    print("wrote", out, "and", meta_path)
    if traces:
        tr = Path(args.traces) if args.traces else out.with_name(out.stem + "_traces.jsonl")
        tr.parent.mkdir(parents=True, exist_ok=True)
        tr.write_text("".join(json.dumps(x) + "\n" for x in traces), encoding="utf-8")
        print("wrote", tr, f"({len(traces)} lines)")

    if probs:
        for x in probs[:50]:
            print("problem:", x)
        print(f"VALIDATION FAILED: {len(probs)} problems, do not use these timings")
        sys.exit(1)
    print("all tokens match the oracle, schema ok\n")
    print(table(summ))
    if "baseline" in variants:
        print()
        print(ratios(summ))


if __name__ == "__main__":
    main()
