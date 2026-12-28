# two-clock scheduler: the rules on a fake engine state, its costs from the trace, the gap bound on a
# fake clock and exact tokens at any G with the tiny qwen2
import math
from types import SimpleNamespace

import pytest
import torch
from pytest import approx
from test_baseline import SPEC, make_reqs
from test_core import Clock, SlowEx
from tiny_model import run_all, tiny_qwen2

from engine.core import Engine
from engine.executor import GraphExecutor
from engine.policy import TwoClockPolicy
from engine.trace import KEYS
from reference.oracle import oracle_tokens


class R:
    replay = False
    # fake request: p prefill, d decode. last is the time of its last commit in seconds
    def __init__(self, rid, state, last=None, left=5):
        self.rid, self.state, self.last = rid, state, last
        self.n_out, self.out = left, []

    def in_prefill(self):
        return self.state == "p"

    def in_decode(self):
        return self.state == "d"

def fake(active, queue=(), max_active=8):
    return SimpleNamespace(active=list(active), queue=list(queue), max_active=max_active,
                           trace=SimpleNamespace(rows=[]), chunk_graphs=False)

def pick(pol, eng, now=1.0):
    got = pol.pick(eng, now)
    return None if got is None else (got[0].rid, got[1])

def rows(eng):
    return [dict(zip(KEYS, x)) for x in eng.trace.rows]


def test_the_four_rules():
    s1, s2, w = R("s1", "d", last=0.90), R("s2", "d", last=0.95), R("w", "p")
    eng = fake([s2, w, s1])  # admission order is not the commit order
    assert pick(TwoClockPolicy(), eng) == ("w", "ttft")  #with G = inf: prefill first
    assert pick(TwoClockPolicy(0), eng) == ("s1", "gap")  # with G = 0 the oldest commit goes first
    assert pick(TwoClockPolicy(0), fake([s2, s1])) == ("s1", "round")  # nothing to prefill, no gap decision
    assert pick(TwoClockPolicy(), fake([])) is None

    # slot: nothing to prefill, 8 slots full and someone waits. fewest tokens left wins, then the oldest commit
    full = [R(f"d{i}", "d", last=0.5 + 0.01 * i, left=10) for i in range(8)]
    full[5].n_out, full[6].n_out = 3, 3
    assert pick(TwoClockPolicy(), fake(full, queue=["q"])) == ("d5", "slot")
    assert pick(TwoClockPolicy(slot=False), fake(full, queue=["q"])) == ("d0", "round")
    assert pick(TwoClockPolicy(), fake(full)) == ("d0", "round")  #nobody waits for a slot
    assert pick(TwoClockPolicy(0), fake(full, queue=["q"])) == ("d0", "gap")  # the slot decode would make others late

    # a slot decode for the only stream is not late for anyone, even at G = 0
    one = R("a", "d", last=0.2, left=2)
    assert pick(TwoClockPolicy(0), fake([one], queue=["q"], max_active=1)) == ("a", "slot")


def test_gap_check_is_edd():
    # first guesses: chunk 50 ms, decode 25 ms. at t = 1 s a chunk ends at 1.05, then s1 gets its token
    # at 1.075 (0.175 after its last one) and s2 at 1.1 (0.15 after). so 175 ms is the threshhold for the chunk
    s1, s2, w = R("s1", "d", last=0.90), R("s2", "d", last=0.95), R("w", "p")
    for order in ([s1, s2, w], [w, s2, s1]):
        assert pick(TwoClockPolicy(176), fake(order)) == ("w", "ttft")
        assert pick(TwoClockPolicy(174), fake(order)) == ("s1", "gap")


def test_costs_come_from_the_trace():
    pol = TwoClockPolicy(100)
    assert pol.cost("prefill") == 0.050 and pol.cost("decode") == 0.025  # first guesses
    eng = fake([])
    # trace rows: step_in, start, end, step_out, kind, ... (engine/trace.py)
    eng.trace.rows += [(0, 0.0, 0.040, 0, "prefill"), (0, 0.04, 0.06, 0, "decode"), (0, 0.06, 0.061, 0, "hit")]
    pol.pick(eng, 0.0)
    assert pol.cost("prefill") == approx(0.040) and pol.cost("decode") == approx(0.020)
    eng.trace.rows += [(0, 0.0, 0.010 + 0.001 * i, 0, "decode") for i in range(9)]
    pol.pick(eng, 0.0)
    assert pol.cost("decode") == approx(0.018)  #slowest of the last 8, the 20 ms one is out of the window
    assert pol.cost("prefill") == approx(0.040)
    assert pol.seen == len(eng.trace.rows)  # every row is read once



def test_options():
    # the numbers of the test above: a chunk of 50 ms and two decodes of 25 ms need a limit of 175 ms
    s1, s2, w = R("s1", "d", last=0.90), R("s2", "d", last=0.95), R("w", "p")
    assert pick(TwoClockPolicy(136, per_stream_ms=20), fake([s1, s2, w])) == ("w", "ttft")  # 136 + 2 * 20
    assert pick(TwoClockPolicy(134, per_stream_ms=20), fake([s1, s2, w])) == ("s1", "gap")

    # batched: one decode serves both. alone the second stream would wait 1.1 - 0.901 = 199 ms
    s3 = R("s3", "d", last=0.901)
    assert pick(TwoClockPolicy(180), fake([s1, s3, w])) == ("s1", "gap")
    assert pick(TwoClockPolicy(180, batched=True), fake([s1, s3, w])) == ("w", "ttft")
    assert pick(TwoClockPolicy(174, batched=True), fake([s1, s3, w])) == ("s1", "gap")

    # mixed: a chunk carries the streams along, so it never has to wait
    assert pick(TwoClockPolicy(0, mixed=True), fake([s1, s2, w])) == ("w", "mixed")
    assert pick(TwoClockPolicy(0, mixed=True), fake([w])) == ("w", "ttft")
    assert pick(TwoClockPolicy(0, mixed=True), fake([s1, s2])) == ("s1", "round")


def test_one_slow_chunk_and_the_cost_guess():
    # numbers of the slow colab round: chunks of 45 ms and one of 69 ms, 7 streams with decodes of 20.4 ms
    # and G = 210. the slowest as the guess blocks every chunk after it, because no new chunk time comes in
    for guess, want in (("max", {"gap"}), ("median", {"ttft"})):
        streams = [R(f"s{i}", "d", last=-0.0204 * i) for i in range(7)]
        eng = fake([*streams, R("w", "p")])
        eng.trace.rows += [(0, 0.0, 0.069 if i == 3 else 0.045, 0, "prefill") for i in range(8)]
        eng.trace.rows += [(0, 0.0, 0.0204, 0, "decode")] * 8
        pol, now, seen = TwoClockPolicy(210, guess=guess), 0.0, set()
        for _ in range(60):  # 60 decodes later nothing has changed
            seen.add(pol.pick(eng, now)[1])
            old = min(streams, key=lambda r: r.last)
            eng.trace.rows.append((0, now, now + 0.0204, 0, "decode"))
            now = old.last = now + 0.0204
        assert seen == want



def test_gap_stays_under_G_on_a_fake_clock():
    # chunk 0.1 ms per token (12.8 ms for 128), decode 1 ms. two streams and a 700 token prompt:
    # one chunk and two decodes fit in 15 ms, so G = 15 lets one chunk in per round
    m = tiny_qwen2()
    reqs = make_reqs([(128, 30), (128, 30), (700, 3)])
    worst = {}
    for gap_ms in (15, math.inf):
        clock = Clock()
        eng = Engine(SlowEx(m, clock), TwoClockPolicy(gap_ms), clock=clock)
        toks, _ = run_all(eng, reqs)
        assert toks == oracle_tokens(m, reqs, "cpu")
        s = eng.trace.summary()
        worst[gap_ms] = max(s["worst_gap"][k]["gap_ms"] for k in ("r0", "r1"))
        if gap_ms == 15:
            assert s["gap_decisions"] > 0
    assert 12.8 < worst[15] <= 15 + 1e-6  # a chunk went in between, but never past G
    assert worst[math.inf] > 60  #prefill first: the 6 chunks of r2 run back to back


def test_extremes_on_a_fake_clock():
    m = tiny_qwen2()
    reqs = make_reqs([(5, 3), (200, 2), (130, 2)])
    clock = Clock()
    eng = Engine(SlowEx(m, clock), TwoClockPolicy(), clock=clock)
    run_all(eng, reqs)
    kinds = [x["kind"] for x in rows(eng)]
    assert kinds == ["prefill"] * 5 + ["decode"] * 4  # prefill first (G = inf): every chunk before any decode

    clock = Clock()
    eng = Engine(SlowEx(m, clock), TwoClockPolicy(0), clock=clock)
    run_all(eng, reqs)
    order = [int(x["req"][1:]) for x in rows(eng)]
    assert order == sorted(order)  # decode first (G = 0): each request runs to its end before the next one starts



@pytest.fixture(scope="module", params=[torch.float32, torch.float16], ids=["fp32", "fp16"])
def model(request):
    return tiny_qwen2().to(request.param)

@pytest.mark.parametrize("gap_ms", [0, 3, 30, math.inf])
def test_exact_at_any_G(model, gap_ms):
    reqs = make_reqs(SPEC + [(3, 5), (40, 6)])  # 12 requests, so some wait for a slot while 8 decode
    eng = Engine(GraphExecutor(model), TwoClockPolicy(gap_ms))
    got, per_step = run_all(eng, reqs)
    assert got == oracle_tokens(model, reqs, "cpu")
    assert all(sum(s.values()) <= 1 for s in per_step)
    reasons = {x["reason"] for x in rows(eng)}
    assert reasons <= {"ttft", "gap", "slot", "round"}
    if gap_ms == math.inf:
        assert "gap" not in reasons and "slot" in reasons
    if gap_ms == 0:
        assert "gap" in reasons
