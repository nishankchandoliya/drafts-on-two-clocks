"""T1 determinism: is the oracle repeatable, bit for bit?

- the oracle twice in the same process: every logits row that picks a token is compared
- the oracle again in a new process (this file run with --hashes): sha256 of every row
- the new process again with CUBLAS_WORKSPACE_CONFIG=:4096:8 set (C4, info only)

If this fails nothing else can be exact, so it runs first
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit.common import add, add_args, compare, load_model, prompts, tally
from reference.oracle import run_one


def oracle_rows(model, reqs, device):
    # tokens and every decision row (kept on the cpu) for each request
    toks, rows = {}, {}
    for r in reqs:
        got = []
        toks[r["request_id"]] = run_one(model, r["prompt_ids"], r["output_tokens"], device,
                                        on_row=lambda x: got.append(x.detach().cpu()))
        rows[r["request_id"]] = got
    return toks, rows


def row_hashes(rows):
    return {k: [hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest() for x in v] for k, v in rows.items()}


def new_process(args, extra_env=None):
    # same prompts and model in a fresh python process, returns its tokens and row hashes
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "hashes.json"
        cmd = [sys.executable, str(Path(__file__).resolve()), "--hashes", str(out), "--model", args.model,
               "--device", args.device, "--dtype", args.dtype] + (["--quick"] if args.quick else [])
        r = subprocess.run(cmd, env=dict(os.environ, **(extra_env or {})), capture_output=True, text=True)
        if r.returncode != 0:
            return None, r.stderr[-2000:]
        return json.loads(out.read_text()), None


def compare_hashes(mine, toks, other):
    t = {"rows": 0, "rows_unequal": 0, "requests_unequal": [], "token_mismatch": []}
    for k, hs in mine.items():
        oh = other["hashes"].get(k, [])
        bad = sum(a != b for a, b in zip(hs, oh)) + abs(len(hs) - len(oh))
        t["rows"] += len(hs)
        t["rows_unequal"] += bad
        if bad:
            t["requests_unequal"].append(k)
        if other["tokens"].get(k) != toks[k]:
            t["token_mismatch"].append(k)
    return t


def run(model, reqs, device, args=None):
    toks1, rows1 = oracle_rows(model, reqs, device)
    toks2, rows2 = oracle_rows(model, reqs, device)
    same = tally()
    for k in rows1:
        for i, (a, b) in enumerate(zip(rows1[k], rows2[k])):
            add(same, compare(a, b), f"{k} row {i}")
    res = {"same_process": same, "tokens_equal": toks1 == toks2,
           "rows": sum(len(v) for v in rows1.values()), "requests": len(reqs)}
    ok = same["unequal"] == 0 and toks1 == toks2

    if args is not None:  # the new process parts need the real command line options
        mine = row_hashes(rows1)
        other, err = new_process(args)
        res["new_process"] = compare_hashes(mine, toks1, other) if other else {"error": err}
        ok = ok and bool(other) and res["new_process"]["rows_unequal"] == 0
        other, err = new_process(args, {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
        res["cublas_workspace_4096_8"] = compare_hashes(mine, toks1, other) if other else {"error": err}
        res["cublas_workspace_4096_8"]["info_only"] = True
    res["pass"] = ok
    np_ = res.get("new_process", {})
    res["summary"] = (f"same process: {same['unequal']}/{same['compared']} rows differ; new process: "
                      f"{np_.get('rows_unequal', 'not run')} rows differ")
    return res



def main():
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("--hashes", required=True, help="write tokens and row hashes here")
    args = ap.parse_args()
    model = load_model(args)
    reqs = prompts(model.config.vocab_size, args.quick)
    toks, rows = oracle_rows(model, reqs, args.device)
    Path(args.hashes).write_text(json.dumps({"tokens": toks, "hashes": row_hashes(rows)}))


if __name__ == "__main__":
    main()
