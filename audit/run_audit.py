"""Numerics audit T1 to T11, every test compares bits (not tolerances)

  python audit/run_audit.py                 # all tests, writes results/audit_<place>.json
  python audit/run_audit.py --tests T2,T5
  python audit/run_audit.py --tests T6,T7,T8,T9,T10   # adds to the same file

The model is loaded once. The result file is saved after every test, so a crash
keeps the tests that already ran
"""
import argparse
import importlib
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit.common import add_args, env_record, load_model, prompts
from bench.env_check import where
from bench.run_practice import git_commit

TESTS = {"T1": "t1_determinism", "T2": "t2_lm_head", "T3": "t3_forward_args", "T4": "t4_graphs", "T5": "t5_kv_layout",
         "T6": "t6_batch_rows", "T7": "t7_mixed_rows", "T8": "t8_chunk_size", "T9": "t9_verify", "T10": "t10_margins",
         "T11": "t11_padded_rows"}
FINDING = {"T2", "T3", "T6", "T7", "T8", "T9"}  # here a difference is a finding to act on, not a bug


def main():
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("--tests", default=",".join(TESTS))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out) if args.out else ROOT / "results" / f"audit_{where()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    model = load_model(args)
    reqs = prompts(model.config.vocab_size, args.quick)
    rec = json.loads(out.read_text()) if out.is_file() else {}
    rec["environment"] = env_record(model, args)
    # one line per run, so a file filled by two runs still shows both machines
    rec.setdefault("runs", []).append({"tests": args.tests, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                       "gpu": rec["environment"]["gpu"], "place": rec["environment"]["place"],
                                       "git_commit": git_commit()})
    rec["prompts"] = {r["request_id"]: [len(r["prompt_ids"]), r["output_tokens"]] for r in reqs}

    failed = []
    for name in args.tests.split(","):
        mod = importlib.import_module(f"audit.{TESTS[name]}")
        t0 = time.perf_counter()
        try:
            res = mod.run(model, reqs, args.device, args)
        except Exception as e:  # keep going, one broken test should not hide the others
            res = {"pass": False, "summary": f"crashed: {type(e).__name__}: {e}"[:500],
                   "traceback": traceback.format_exc()[-3000:]}
        res["seconds"] = round(time.perf_counter() - t0, 1)
        rec[name] = res
        out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
        if name == "T10":
            flag = "INFO" if "rows" in res else "FAIL"
        elif name in FINDING:
            flag = {True: "SAME", False: "DIFF", None: "PART"}[res.get("pass")]
        else:
            flag = {True: "PASS", False: "FAIL", None: "PART"}[res.get("pass")]
        failed += [name] * (flag == "FAIL")
        print(f"{name} {flag:4s} {res['seconds']:6.1f} s  {res['summary']}", flush=True)
    print("wrote", out)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
