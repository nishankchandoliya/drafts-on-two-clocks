"""Check a results file before trusting or committing it

- the schema from the brief: environment fields, both workloads, the variants,
  3 trials each, the 4 trial fields keyed by request id
- every request present, exact token counts, python ints, one commit time per token
- commit times never go back and never come before the scheduled arrival
- scheduled times match the fixture (pressure: trigger + offset for the long requests)
- every token list equals the oracle, when oracle tokens are given

  python bench/validate.py results/practice.json --oracle results/oracle/public_check_kaggle.json
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.env_check import TARGET_REVISION
from bench.metrics import WORKLOADS, summary, table

ENV_KEYS = ("gpu", "torch", "transformers", "target_revision")
TRIAL_KEYS = ("peak_allocated_mib", "token_ids", "scheduled_arrival_ms", "commit_ms")
VARIANTS = ("baseline", "optimized", "ablation")
TOL = 0.01  # ms. times in the file are rounded to 1 us


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def check_trial(trial, reqs, pressure, oracle=None, name="trial"):
    p = []
    miss = [k for k in TRIAL_KEYS if k not in trial]
    if miss:
        return [f"{name}: missing {miss}"]
    ids = {r["request_id"] for r in reqs}
    for key in TRIAL_KEYS[1:]:
        if set(trial[key]) != ids:
            p.append(f"{name}: {key} has the wrong request ids {sorted(set(trial[key]) ^ ids)}")
    if p:
        return p
    peak = trial["peak_allocated_mib"]
    if type(peak) not in (int, float) or peak < 0:
        p.append(f"{name}: bad peak_allocated_mib {peak!r}")

    for r in reqs:
        k = r["request_id"]
        toks, com, arr = trial["token_ids"][k], trial["commit_ms"][k], trial["scheduled_arrival_ms"][k]
        if len(toks) != r["output_tokens"]:
            p.append(f"{name}/{k}: {len(toks)} tokens, expected {r['output_tokens']}")
        if any(type(t) is not int for t in toks):
            p.append(f"{name}/{k}: a token is not an int")
        if len(com) != len(toks):
            p.append(f"{name}/{k}: {len(com)} commit times for {len(toks)} tokens")
        if any(b < a for a, b in zip(com, com[1:])):
            p.append(f"{name}/{k}: commit times go back")
        if com and com[0] < arr - TOL:
            p.append(f"{name}/{k}: first commit at {com[0]} before its arrival {arr}")
        if oracle is not None and toks != oracle[k]:
            p.append(f"{name}/{k}: differs from the oracle at position {first_diff(toks, oracle[k])}")

    # scheduled times: fixture time, or trigger + offset for the held back pressure requests
    trig = None
    if pressure:
        fourth = [trial["commit_ms"][r["request_id"]][3] for r in reqs
                  if r.get("steady") and len(trial["commit_ms"][r["request_id"]]) >= 4]
        trig = min(fourth) if fourth else None
    for r in reqs:
        k = r["request_id"]
        if not pressure or r.get("steady"):
            want = float(r["arrival_ms"])
        elif trig is None:
            p.append(f"{name}/{k}: no trigger time, no steady stream reached 4 tokens")
            continue
        else:
            want = trig + float(r["arrival_ms"])
        if abs(trial["scheduled_arrival_ms"][k] - want) > TOL:
            p.append(f"{name}/{k}: scheduled at {trial['scheduled_arrival_ms'][k]}, expected {want}")
    return p


def validate(results, inputs, oracle=None, variants=VARIANTS, n_trials=3):
    p = []
    env = results.get("environment", {})
    for k in ENV_KEYS:
        if not env.get(k):
            p.append(f"environment.{k} is missing")
    if env.get("target_revision") and env["target_revision"] != TARGET_REVISION:
        p.append(f"environment.target_revision is not the pinned {TARGET_REVISION}")
    wl = results.get("workloads", {})
    for w in WORKLOADS:
        for v in variants:
            trials = wl.get(w, {}).get(v, {}).get("trials")
            if not isinstance(trials, list) or len(trials) != n_trials:
                p.append(f"{w}.{v}: expected a list of {n_trials} trials")
                continue
            for i, t in enumerate(trials):
                p += check_trial(t, inputs[w], w == "pressure", oracle, f"{w}.{v}[{i}]")
    return p


def load_oracle(path):
    # accepts the oracle check file, a run meta file or a plain {request_id: tokens} file
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return d.get("oracle_all_rows") or d.get("oracle") or d



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--oracle", default=None, help="json file with oracle tokens")
    ap.add_argument("--inputs", default=str(ROOT / "public-inputs.json"))
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--trials", type=int, default=3)
    args = ap.parse_args()

    results = json.loads(Path(args.results).read_text(encoding="utf-8"))
    inputs = json.loads(Path(args.inputs).read_text(encoding="utf-8"))
    oracle = load_oracle(args.oracle) if args.oracle else None
    if oracle is None:
        print("no oracle given: tokens are not compared")
    probs = validate(results, inputs, oracle, args.variants.split(","), args.trials)
    for x in probs:
        print("problem:", x)
    if probs:
        sys.exit(1)
    print("ok")
    print(table(summary(results, inputs, oracle)))


if __name__ == "__main__":
    main()
