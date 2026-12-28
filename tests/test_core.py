# engine core on cpu: the tiny qwen2 through the cpu path of the graph executor, fake models for the
# canary and a fake clock for the trace
import json
import math
from types import SimpleNamespace

import pytest
import torch
from pytest import approx
from test_baseline import SPEC, make_reqs
from tiny_model import ROOT, FakeRows, run_all, tiny_qwen2

import submission
from bench.driver import run_replay, warmup
from bench.run_practice import make_factories
from bench.run_practice import run_all as practice_run_all
from bench.validate import validate
from engine.core import Engine
from engine.executor import EagerExecutor, GraphExecutor, LeanExecutor
from engine.policy import BaselineOrderPolicy, TwoClockPolicy
from engine.trace import KEYS
from reference.baseline import BaselineEngine
from reference.oracle import CHUNK, oracle_tokens


@pytest.fixture(scope="module", params=[torch.float32, torch.float16], ids=["fp32", "fp16"])
def model(request):
    return tiny_qwen2().to(request.param)

def engine(model, **kw):
    return Engine(GraphExecutor(model), BaselineOrderPolicy(), **kw)

def rows(eng):
    return [dict(zip(KEYS, x)) for x in eng.trace.rows]


def two_traces(vocab=256):
    # small burst and pressure traces: chunk edges, output 1, late arrivals, steady streams
    g = torch.Generator().manual_seed(5)
    ids = lambda n: torch.randint(0, vocab, (n,), generator=g).tolist()
    burst = [dict(request_id=f"b{i}", arrival_ms=t, prompt_ids=ids(n), output_tokens=o, steady=False)
             for i, (t, n, o) in enumerate([(0, 5, 3), (0, 129, 4), (0, 300, 1), (15, 40, 2), (15, 128, 5)])]
    pressure = [dict(request_id=f"s{i}", arrival_ms=0, prompt_ids=ids(10), output_tokens=12, steady=True)
                for i in range(4)]
    pressure += [dict(request_id=f"p{i}", arrival_ms=t, prompt_ids=ids(200), output_tokens=3, steady=False)
                 for i, t in enumerate([0, 10])]
    return {"burst": burst, "pressure": pressure}



def test_engine_equals_oracle(model):
    reqs = make_reqs(SPEC)
    want = oracle_tokens(model, reqs, "cpu")
    got, per_step = run_all(engine(model), reqs)
    assert got == want
    assert all(sum(s.values()) <= 1 for s in per_step)  #one forward per step, so at most one commit

def test_kv_follows_each_request(model):
    reqs = make_reqs(SPEC)
    eng = engine(model)
    left = sum(r["output_tokens"] for r in reqs)
    for i in range(10000):
        n = []
        eng.step(reqs if i == 0 else [], lambda rid, tok: n.append(tok))
        left -= len(n)
        assert len(eng.active) <= 8
        for r in eng.active:
            assert r.cache.get_seq_length() == r.kv()  # the cache really holds what the request thinks
        if left == 0:
            break
    assert not eng.active and not eng.queue
    # a released request dropped its cache, the trace kept how much it held
    c = model.config
    per_token = c.num_hidden_layers * 2 * c.num_key_value_heads * (c.hidden_size // c.num_attention_heads)
    for r in reqs:
        n_kv = len(r["prompt_ids"]) + r["output_tokens"] - 1  #the last token is never fed back
        assert eng.trace.reqs[r["request_id"]]["kv_mib"] == approx(n_kv * per_token * model.dtype.itemsize / 2**20)


def test_same_forwards_as_the_baseline(model):
    reqs = make_reqs(SPEC)
    base = BaselineEngine(model, "cpu")
    run_all(base, reqs)
    eng = engine(model)
    run_all(eng, reqs)
    got = rows(eng)
    assert [(x["kind"], x["req"], x["new"]) for x in got] == [(kind, rid, n) for _, kind, rid, n in base.log]
    assert all(x["reason"] == ("ttft" if x["kind"] == "prefill" else "round") for x in got)



def test_output_one_ends_after_prefill(model):
    reqs = make_reqs([(300, 1), (5, 3)])
    eng = engine(model)
    toks, _ = run_all(eng, reqs)
    mine = [(x["kind"], x["new"], x["commit"]) for x in rows(eng) if x["req"] == "r0"]
    assert mine == [("prefill", 128, False), ("prefill", 128, False), ("prefill", 44, True)]
    assert len(toks["r0"]) == 1 and "released" in eng.trace.reqs["r0"]

def test_canary():
    canary = json.loads((ROOT / "adapter-canary.json").read_text(encoding="utf-8"))
    r = canary["request"]
    fake = FakeRows(canary["next_token_logits"], len(r["prompt_ids"]))
    eng = Engine(EagerExecutor(fake, "cpu"), BaselineOrderPolicy(), eos_id=canary["eos_id"])
    toks, _ = run_all(eng, [r])
    assert toks[r["request_id"]] == canary["expected_token_ids"]  # 5, 2, 0, 7: a tie and an eos in the middle

def test_eos_is_ordinary():
    rows_ = [[5, 0, 0, 0]] * 10  # every row says eos (id 0)
    req = {"request_id": "e", "arrival_ms": 0, "prompt_ids": [3, 3, 3], "output_tokens": 10}
    eng = Engine(EagerExecutor(FakeRows(rows_, 3), "cpu"), BaselineOrderPolicy(), eos_id=0)
    toks, _ = run_all(eng, [req])
    assert toks["e"] == [0] * 10


class R:
    replay = False
    def __init__(self, rid, state):
        self.rid, self.state = rid, state  # p: prefill, d: decode, x: finished

    def in_prefill(self):
        return self.state == "p"

    def in_decode(self):
        return self.state == "d"

    def finished(self):
        return self.state == "x"

def test_round_plan():
    a, b, c, d = R("a", "d"), R("b", "p"), R("c", "d"), R("d", "p")
    eng = SimpleNamespace(active=[a, b, c, d], queue=[])
    pol = BaselineOrderPolicy()
    got = [pol.pick(eng, 0.0)]
    eng.active.append(R("e", "p"))  #admitted in the middle of the round, waits for the next one
    got += [pol.pick(eng, 0.0), pol.pick(eng, 0.0)]
    assert [(r.rid, why) for r, why in got] == [("a", "round"), ("c", "round"), ("b", "ttft")]
    b.state = "d"  # its last chunk gave the first token
    got = [pol.pick(eng, 0.0) for _ in range(4)]
    assert [(r.rid, why) for r, why in got] == [("a", "round"), ("b", "round"), ("c", "round"), ("d", "ttft")]
    assert BaselineOrderPolicy().pick(SimpleNamespace(active=[], queue=[]), 0.0) is None



class Clock:
    def __init__(self):
        self.t = 0.0  # seconds

    def __call__(self):
        return self.t

class SlowEx(EagerExecutor):
    # on the fake clock a chunk takes 0.1 ms per token and a decode 1 ms, the rest takes no time
    def __init__(self, model, clock):
        super().__init__(model, "cpu")
        self.clock = clock

    def prefill(self, cache, ids):
        self.clock.t += 0.0001 * len(ids)
        return super().prefill(cache, ids)

    def decode(self, cache, token):
        self.clock.t += 0.001
        return super().decode(cache, token)


def test_trace_on_a_fake_clock():
    m = tiny_qwen2()
    clock = Clock()
    eng = Engine(SlowEx(m, clock), BaselineOrderPolicy(), clock=clock)
    run_all(eng, make_reqs([(5, 4), (200, 2)]))
    got = rows(eng)
    assert [(x["kind"][0], x["req"]) for x in got] == [("p", "r0"), ("d", "r0"), ("p", "r1"), ("d", "r0"),
                                                       ("p", "r1"), ("d", "r0"), ("d", "r1")]
    assert [x["end"] * 1000 for x in got] == approx([0.5, 1.5, 14.3, 15.3, 22.5, 23.5, 24.5])
    assert [x["kv"] for x in got] == [5, 6, 128, 7, 200, 8, 201]
    s = eng.trace.summary()
    # r0 waits 13.8 ms for its third token and the 128 token chunk of r1 (row 2) is the longest forward in there
    g = s["worst_gap"]["r0"]
    assert g["gap_ms"] == approx(13.8) and g["token"] == 2 and g["forwards"] == 2
    assert g["longest"] == {"row": 2, "kind": "prefill", "req": "r1", "new": 128, "ms": approx(12.8)}
    assert s["worst_gap"]["r1"]["gap_ms"] == approx(2.0) and s["worst_gap"]["r1"]["forwards"] == 2
    assert s["forwards"] == {"prefill": 3, "decode": 4} and s["reasons"] == {"ttft": 3, "round": 4}
    assert s["admissions"] == s["releases"] == 2
    assert s["gap_decisions"] == s["slot_decisions"] == s["prefix_hit_tokens"] == s["twin_hits"] == 0
    assert s["decode_ms"]["p50"] == approx(1.0) and s["outside_ms"]["max"] == approx(0.0)

    #json lines: tags on every line, times in ms from the given start
    recs = json.loads(json.dumps(eng.trace.records(0.0, workload="burst", variant="ablation", round=1)))
    assert [x["type"] for x in recs] == ["forward"] * 7 + ["request"] * 2 + ["summary"]
    assert all((x["workload"], x["variant"], x["round"]) == ("burst", "ablation", 1) for x in recs)
    assert recs[2]["end"] == approx(14.3) and recs[7]["req"] == "r0" and recs[7]["released"] == approx(23.5)

def test_through_the_driver(model):
    # real clock, late arrivals, the pressure trigger and every rule check of the driver
    data = two_traces()
    want = oracle_tokens(model, data["burst"] + data["pressure"], "cpu")
    warmup(lambda: engine(model), vocab=256)
    for w in data:
        eng = engine(model)
        res = run_replay(eng, data[w], w == "pressure", vocab=256)
        assert res["tokens"] == {r["request_id"]: want[r["request_id"]] for r in data[w]}
        # the engine's commit times sit just before the driver's stamps once both use the replay start
        recs = eng.trace.records(res["t0"])
        ends = {k: [x["end"] for x in recs if x["type"] == "forward" and x["commit"] and x["req"] == k]
                for k in res["commits"]}
        for k, ts in res["commits"].items():
            assert len(ends[k]) == len(ts)
            assert all(-0.001 <= b - a < 50 for a, b in zip(ends[k], ts))  # records() rounds to 1 us

def test_submission_variants():
    m = tiny_qwen2()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    ctx = SimpleNamespace(target=m, device="cpu", eos_id=0, max_active=8)
    e1 = submission.make_engine(ctx, "ablation")
    e2 = submission.make_engine(ctx, "ablation")
    assert isinstance(e1, Engine) and isinstance(e1.policy, BaselineOrderPolicy)
    assert e1.ex is e2.ex  #built once, kept between calls
    assert e1.queue is not e2.queue and e1.trace is not e2.trace and e1.policy is not e2.policy
    with pytest.raises(ValueError):
        submission.make_engine(ctx, "baseline")
    m2 = tiny_qwen2(seed=1)
    e3 = submission.make_engine(SimpleNamespace(target=m2, device="cpu", eos_id=0, max_active=8), "ablation")
    assert e3.ex is not e1.ex and e3.ex.model is m2

    reqs = make_reqs([(130, 3), (7, 2)])
    toks, _ = run_all(submission.make_engine(ctx, "ablation"), reqs)
    assert toks == oracle_tokens(m, reqs, "cpu")
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())  #weights only read


def test_chunk_graphs_in_the_engine(model):
    # full chunks go through the graphs, the shorter last ones through the model. nothing else changes:
    # same tokens, same forwards in the same order and the same blocks in the prefix cache
    ctx = SimpleNamespace(target=model, device="cpu", eos_id=0, max_active=8)
    reqs = make_reqs([(130, 6), (7, 9), (300, 4), (128, 3), (256, 1), (768, 2), (300, 5)])
    reqs[-1]["prompt_ids"] = reqs[2]["prompt_ids"][:256] + reqs[-1]["prompt_ids"][256:]  #shares two blocks
    got = {}
    for on in (False, "full"):
        eng = submission.build(ctx, scheduler=False, chunk_graphs=on)
        calls, ex = [], eng.ex
        log = lambda name, f: lambda cache, ids: calls.append((name, len(ids))) or f(cache, ids)
        eng.ex = SimpleNamespace(new_cache=ex.new_cache, decode=ex.decode, block=ex.block, load=ex.load, device=ex.device,
                                 prefill=log("model", ex.prefill), prefill_graph=log("graph", ex.prefill_graph))
        toks, _ = run_all(eng, reqs)
        assert toks == oracle_tokens(model, reqs, "cpu")
        got[on] = [(x["kind"], x["req"], x["new"]) for x in rows(eng)], calls, eng.prefix.blocks
    assert got[False][0] == got["full"][0] and {n for n, _ in got[False][1]} == {"model"}
    assert all((name == "graph") == (n == CHUNK) for name, n in got["full"][1])
    assert [n for _, n in got[False][1]] == [n for _, n in got["full"][1]]
    a, b = got[False][2], got["full"][2]
    assert list(a) == list(b) and len(a) >= 10
    for (kv1, row1), (kv2, row2) in zip(a.values(), b.values()):
        assert all(torch.equal(p, q) for p, q in zip((*kv1, row1), (*kv2, row2)))


def test_practice_run_with_traces():
    m = tiny_qwen2()
    ctx = SimpleNamespace(target=m, device="cpu", eos_id=0, max_active=8)
    data = two_traces()
    f = {"baseline": lambda: BaselineEngine(m, "cpu"), "ablation": lambda: submission.make_engine(ctx, "ablation")}
    traces = []
    results, meta = practice_run_all(f, data, rounds=2, vocab=256, log=lambda s: None, traces=traces)
    oracle = oracle_tokens(m, data["burst"] + data["pressure"], "cpu")
    rec = {"environment": {"gpu": "cpu test", "torch": "x", "transformers": "y",
                           "target_revision": "8faed761d45a263340a0528343f099c05c9a4323"},
           "workloads": results}
    assert validate(rec, data, oracle, ["baseline", "ablation"], 2) == []
    # only our engine has a trace: one block per replay with its own tags
    assert {(x["workload"], x["variant"], x["round"]) for x in traces} == \
        {(w, "ablation", r) for w in ("burst", "pressure") for r in range(2)}
    assert sum(x["type"] == "summary" for x in traces) == 4
    n_fwd = sum(math.ceil(len(r["prompt_ids"]) / CHUNK) + r["output_tokens"] - 1 for r in data["burst"])
    assert sum(x["type"] == "forward" and x["workload"] == "burst" and x["round"] == 0 for x in traces) == n_fwd
    json.dumps(traces)


def test_optimized_and_switches():
    m = tiny_qwen2()
    ctx = SimpleNamespace(target=m, device="cpu", eos_id=0, max_active=8)
    e1, e2 = submission.make_engine(ctx, "optimized"), submission.make_engine(ctx, "optimized")
    pol = submission.build(ctx).policy
    assert isinstance(e1.policy, BaselineOrderPolicy) and isinstance(pol, TwoClockPolicy) and pol.G == 0.210
    assert e1.prefix is not None and e1.prefix is not e2.prefix  # a new empty prefix cache every call
    assert e1.ex is e2.ex and not e1.prefix.blocks
    e = submission.make_engine(ctx, "ablation")
    assert isinstance(e.ex, LeanExecutor) and e.prefix is not None and not e.chunk_graphs
    assert submission.build(ctx, prefix=False).prefix is None

    # every setting on both small traces, plus two burst requests that share blocks with earlier ones
    data = two_traces()
    b = data["burst"]
    b.append(dict(request_id="b5", arrival_ms=30, prompt_ids=b[1]["prompt_ids"][:128] + [1, 2, 3],
                  output_tokens=2, steady=False))
    b.append(dict(request_id="b6", arrival_ms=40, prompt_ids=list(b[4]["prompt_ids"]), output_tokens=3, steady=False))
    names = ["baseline", "optimized", "ablation", *submission.DEV, "v1+chunks", "no-sched+chunks", "v1+allchunks",
             "optimized+lookup+guard", "optimized+twins", "optimized+pipe", "optimized+pipe+twins"]
    results, _ = practice_run_all(make_factories(ctx, names), data, rounds=1, vocab=256, log=lambda s: None)
    oracle = oracle_tokens(m, data["burst"] + data["pressure"], "cpu")
    rec = {"environment": {"gpu": "cpu test", "torch": "x", "transformers": "y",
                           "target_revision": "8faed761d45a263340a0528343f099c05c9a4323"},
           "workloads": results}
    assert validate(rec, data, oracle, names, 1) == []
