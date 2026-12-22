# the kit's adapter canary: synthetic logits, expected tokens 5, 2, 0, 7
import json

from tiny_model import ROOT, FakeRows, run_all

from reference.baseline import BaselineEngine
from reference.oracle import run_one

CANARY = json.loads((ROOT / "adapter-canary.json").read_text(encoding="utf-8"))
REQ = CANARY["request"]


def fake():
    return FakeRows(CANARY["next_token_logits"], len(REQ["prompt_ids"]))


def test_oracle_canary():
    got = run_one(fake(), REQ["prompt_ids"], REQ["output_tokens"], "cpu")
    assert got == CANARY["expected_token_ids"]  # tie at step 2 picks 2, eos at step 3 does not stop


def test_baseline_canary():
    toks, _ = run_all(BaselineEngine(fake(), "cpu"), [REQ])
    assert toks[REQ["request_id"]] == CANARY["expected_token_ids"]


def test_eos_is_ordinary():
    # every row says eos (id 0), the request still gets all its tokens
    rows = [[5, 0, 0, 0]] * 10
    req = {"request_id": "e", "arrival_ms": 0, "prompt_ids": [3, 3, 3], "output_tokens": 10}
    toks, _ = run_all(BaselineEngine(FakeRows(rows, 3), "cpu"), [req])
    assert toks["e"] == [0] * 10
