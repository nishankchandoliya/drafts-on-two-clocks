"""Check the oracle and the baseline engine on the public prompts (needs a T4)

- oracle tokens for all 24 public requests, with lm_head on all rows of the
  last chunk (a plain model call) and with lm_head on the last row only
- the baseline engine with every request delivered at once, compared token by
  token with the oracle
No timing here, the driver does that. Writes results/oracle/public_check_<place>.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from bench.env_check import TARGET, TARGET_REVISION, load_prepare, where
from reference.baseline import BaselineEngine
from reference.oracle import oracle_tokens


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def load_inputs():
    f = ROOT / "public-inputs.json"
    if not f.is_file():  # same as the kit command, tokenizer only
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
        manifest = json.loads((ROOT / "public-workloads.json").read_text(encoding="utf-8"))
        f.write_text(json.dumps(load_prepare()(manifest, tok), indent=2) + "\n", encoding="utf-8")
    return json.loads(f.read_text(encoding="utf-8"))


def run_engine(engine, reqs):
    toks = {r["request_id"]: [] for r in reqs}
    emit = lambda rid, t: toks[rid].append(t)
    engine.step([{k: r[k] for k in ("request_id", "arrival_ms", "prompt_ids", "output_tokens")} for r in reqs], emit)
    while any(len(toks[r["request_id"]]) < r["output_tokens"] for r in reqs):
        engine.step([], emit)
    return toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out) if args.out else ROOT / "results" / "oracle" / f"public_check_{where()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16)
    model = model.to("cuda").eval()
    data = load_inputs()
    reqs = data["burst"] + data["pressure"]

    rec = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "target_revision": TARGET_REVISION}
    t0 = time.perf_counter()
    all_rows = oracle_tokens(model, reqs, "cuda")
    rec["oracle_s"] = round(time.perf_counter() - t0, 1)
    last_row = oracle_tokens(model, reqs, "cuda", last_row_only=True)

    # does computing only the last logits row change any token?
    rec["lm_head_variant_diffs"] = {k: first_diff(all_rows[k], last_row[k]) for k in all_rows
                                    if all_rows[k] != last_row[k]}

    # baseline engine, one replay per workload with everything delivered at once
    mism = {}
    for name in ("burst", "pressure"):
        got = run_engine(BaselineEngine(model, "cuda"), data[name])
        for r in data[name]:
            k = r["request_id"]
            if got[k] != all_rows[k]:
                mism[k] = first_diff(got[k], all_rows[k])
    rec["baseline_mismatches"] = mism
    rec["baseline_exact"] = f"{24 - len(mism)}/24"
    rec["oracle_all_rows"] = all_rows
    rec["oracle_last_row"] = last_row

    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print("wrote", out)
    print("oracle time:", rec["oracle_s"], "s")
    print("lm_head variants differ on:", rec["lm_head_variant_diffs"] or "nothing")
    print("baseline exact:", rec["baseline_exact"], mism or "")


if __name__ == "__main__":
    main()
