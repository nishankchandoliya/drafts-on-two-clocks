# baseline engine against the oracle on a tiny random qwen2 (cpu, fp32)
import random

import pytest
from tiny_model import run_all, tiny_qwen2

from reference.baseline import BaselineEngine
from reference.oracle import oracle_tokens, run_one


def make_reqs(spec, seed=1, vocab=256):
    rng = random.Random(seed)
    return [{"request_id": f"r{i}", "arrival_ms": 0, "output_tokens": n_out,
             "prompt_ids": [rng.randrange(vocab) for _ in range(n_prompt)]}
            for i, (n_prompt, n_out) in enumerate(spec)]


# prompt lengths around the chunk edges, outputs from 1 to 64, more than 8 requests
SPEC = [(1, 1), (5, 7), (127, 3), (128, 2), (129, 5), (300, 64), (256, 1), (2, 12), (64, 4), (200, 9)]


@pytest.fixture(scope="module")
def model():
    return tiny_qwen2()


def test_baseline_equals_oracle(model):
    reqs = make_reqs(SPEC)
    want = oracle_tokens(model, reqs, "cpu")
    got, per_step = run_all(BaselineEngine(model, "cpu"), reqs)
    assert got == want
    for r in reqs:
        assert len(got[r["request_id"]]) == r["output_tokens"]
    assert all(n <= 1 for step in per_step for n in step.values())  # at most one commit per request per step


def test_fifo_and_eight_slots(model):
    reqs = make_reqs(SPEC)
    eng = BaselineEngine(model, "cpu")
    first_step = {}
    done_step = {}
    toks = {r["request_id"]: [] for r in reqs}
    need = {r["request_id"]: r["output_tokens"] for r in reqs}
    step = 0
    while any(len(toks[k]) < need[k] for k in need):
        def emit(rid, tok):
            toks[rid].append(tok)
            first_step.setdefault(rid, step)
            if len(toks[rid]) == need[rid]:
                done_step[rid] = step
        eng.step(reqs if step == 0 else [], emit)
        assert len(eng.active) <= 8
        step += 1
    # r8 and r9 only start after a slot frees up
    admitted = [rid for _, _, rid, _ in eng.log]
    first_fwd = {rid: admitted.index(rid) for rid in need}
    assert first_fwd["r8"] > min(first_fwd[k] for k in need)
    assert min(done_step.values()) <= first_step["r8"]
    # admission order is fifo
    prefill_order = [rid for _, kind, rid, _ in eng.log if kind == "prefill"]
    assert list(dict.fromkeys(prefill_order)) == [f"r{i}" for i in range(10)]


def test_step_order(model):
    # a: short prompt, b: long prompt. check the exact forward order of the first steps
    reqs = make_reqs([(5, 4), (300, 3)])
    eng = BaselineEngine(model, "cpu")
    run_all(eng, reqs)
    log = [(s, kind, rid, n) for s, kind, rid, n in eng.log]
    assert log[:6] == [
        (0, "prefill", "r0", 5),     # a gets its first token
        (1, "decode", "r0", 1),      # then a decodes every step
        (1, "prefill", "r1", 128),   # and b prefills one chunk per step
        (2, "decode", "r0", 1),
        (2, "prefill", "r1", 128),
        (3, "decode", "r0", 1),
    ]
    assert log[6] == (3, "prefill", "r1", 44)  # last partial chunk, 300 = 128 + 128 + 44
    assert log[7] == (4, "decode", "r1", 1)    # a is done (4 tokens), b decodes from the next step


def test_last_row_variant_runs(model):
    reqs = make_reqs([(129, 3), (40, 2)])
    for r in reqs:
        toks = run_one(model, r["prompt_ids"], r["output_tokens"], "cpu", last_row_only=True)
        assert len(toks) == r["output_tokens"]


def test_oracle_disk_cache(model, tmp_path):
    reqs = make_reqs([(10, 3)])
    a = oracle_tokens(model, reqs, "cpu", cache_dir=tmp_path)
    assert len(list(tmp_path.glob("*.json"))) == 1
    b = oracle_tokens(None, reqs, "cpu", cache_dir=tmp_path)  # second call must come from disk
    assert a == b
