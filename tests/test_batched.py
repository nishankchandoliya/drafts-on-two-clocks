# switches: the default is v1.0. batched decode and mixed batches: right rows, right requests, taint and
# the self test. the tiny model in fp32 has wide margins, so here the tokens still match the oracle
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_baseline import make_reqs
from tiny_model import run_all, tiny_qwen2

import submission
from audit import batch_bits
from engine.batch import self_test
from engine.config import CLASS, NAMED, V1, same_bits, setting
from engine.costs import Costs
from engine.executor import ROWS, GraphExecutor, LeanExecutor
from engine.policy import BaselineOrderPolicy
from engine.trace import KEYS
from reference.oracle import oracle_tokens
from sim.sim import SimClock, SimExecutor

ROOT = Path(__file__).resolve().parents[1]
SPEC = [(130, 12), (7, 20), (300, 9), (128, 5), (64, 16), (256, 1), (90, 24), (200, 6), (150, 8), (300, 7)]


@pytest.fixture(scope="module")
def ctx():
    return SimpleNamespace(target=tiny_qwen2(), device="cpu", eos_id=0, max_active=8)

def rows(eng):
    return [dict(zip(KEYS, x)) for x in eng.trace.rows]


def test_settings():
    assert setting("v1") == V1 and set(CLASS) == set(V1)
    assert not V1["batched"] and not V1["mixed"] and V1["guess"] == "max" and V1["per_stream_ms"] == 0
    assert not V1["chunk_graphs"] and setting("no-sched+chunks") == {**V1, "scheduler": False, "chunk_graphs": "full"}
    # what the judge calls: the same engine with every forward as graphs and with none
    a, b = setting("optimized"), setting("ablation")
    assert a == {**V1, "scheduler": False, "chunk_graphs": "all"} and {k for k in a if a[k] != b[k]} == {"graphs", "chunk_graphs"}
    assert same_bits(a) and same_bits(b) and not same_bits(setting("optimized+lookup+guard")) and not same_bits(setting("mixed"))
    s = setting("optimized+lookup5+guard+twins")
    assert (s["lookup"], s["guard"], s["twins"], s["draft"]) == (5, 6, True, 0)
    assert setting("v1+sched+noprefix") == {**V1, "prefix": False} and setting("optimized+guard12+draft")["guard"] == 12
    s = setting("v1+g75+n20+med")
    assert (s["gap_ms"], s["per_stream_ms"], s["guess"]) == (75, 20, "median")
    assert setting("batched+g120") == {**V1, "batched": "force", "gap_ms": 120}
    assert setting("mixed")["mixed"] == 128 and setting("mixed+c256+g90") == {**V1, "batched": "force", "mixed": 256, "gap_ms": 90}
    for bad in ("fast", "optimized+x3", "optimized+g", "optimized+", "optimized+med3", "optimized+G9"):
        with pytest.raises(ValueError):
            setting(bad)
    assert NAMED["v1"] == {} and V1["gap_ms"] == 210  #setting() hands out copies

def test_build_takes_the_switches(ctx):
    assert isinstance(submission.build(ctx, graphs=False).ex, LeanExecutor)
    pol = submission.build(ctx, **setting("v1+g75+n20+med")).policy
    assert pol.G == 0.075 and pol.per_stream == 0.020 and pol.guess == "median"
    e = submission.build(ctx)
    assert not e.batched and not e.mixed and not e.policy.batched and not e.policy.mixed and not e.chunk_graphs
    assert e.guard is None and e.drafts is None and e.twins is None
    with pytest.raises(ValueError):
        submission.build(ctx, batch=True)
    m = SimpleNamespace(target=tiny_qwen2(seed=2), device="cpu", eos_id=0, max_active=8)
    e = submission.build(m, chunk_graphs="full")
    assert e.chunk_graphs and list(submission.build(m, chunk_graphs="full").ex.chunks) == [128]  # captured once
    e = submission.make_engine(m, "optimized")
    assert set(e.ex.chunks) == set(ROWS) and isinstance(e.policy, BaselineOrderPolicy)
    for bad in (dict(batched="force", scheduler=False), dict(mixed=128, graphs=False), dict(mixed=100),
                dict(chunk_graphs="all", graphs=False), dict(lookup=8), dict(lookup=3, draft=3), dict(lookup=2, batched="force"),
                dict(pipeline=True), dict(pipeline=True, scheduler=False, lookup=3)):
        with pytest.raises(ValueError):
            submission.build(ctx, **bad)


def test_batch_rows_are_the_single_rows():
    # streams with different KV lengths, 6 steps. close, not equal: that is what class G means
    m = tiny_qwen2()
    ex = GraphExecutor(m)
    g = torch.Generator().manual_seed(1)
    prompts = [torch.randint(0, 256, (n,), generator=g).tolist() for n in (3, 128, 200, 41, 260)]
    one, two = [batch_bits.start(ex, p) for p in prompts], [batch_bits.start(ex, p)[0] for p in prompts]
    toks = [t for _, t in one]
    for _ in range(6):
        want = [ex.decode(c, t).clone() for (c, _), t in zip(one, toks)]
        got = ex.decode_batch(two, toks)
        assert torch.allclose(got, torch.stack(want), atol=1e-4)
        toks = [torch.argmax(w).item() for w in want]
    for (a, _), b in zip(one, two):
        assert a.get_seq_length() == b.get_seq_length()
        assert torch.allclose(a.layers[1].keys, b.layers[1].keys, atol=1e-4)

    # a chunk with past and without, plus the same streams
    ids = torch.randint(0, 256, (250,), generator=g)
    a, b = ex.new_cache(), ex.new_cache()
    for s in (0, 128):
        row = ex.prefill(a, ids[s:s + 128])
        want = [row.clone()] + [ex.decode(c, t).clone() for (c, _), t in zip(one, toks)]
        got = ex.mixed(b, ids[s:s + 128], two, toks)
        assert torch.allclose(got, torch.stack(want), atol=1e-4)
    assert a.get_seq_length() == b.get_seq_length() == 250
    c = ex.new_cache()  # the same prompt as one chunk of 250
    got = ex.mixed(c, ids, two[:2], toks[:2])
    assert torch.allclose(got[0], row, atol=1e-4) and torch.allclose(c.layers[0].values, a.layers[0].values, atol=1e-4)


@pytest.mark.parametrize("name", ["batched", "mixed", "batched+g50", "mixed+g0", "mixed+c256"])
def test_engine_with_shared_forwards(ctx, name):
    reqs = make_reqs(SPEC)
    eng = submission.build(ctx, **setting(name))
    toks, per_step = run_all(eng, reqs)
    assert toks == oracle_tokens(ctx.target, reqs, "cpu")
    assert max(n for s in per_step for n in s.values()) <= 2
    got = rows(eng)
    assert any(x["kind"] == "with" for x in got)
    assert any(x["kind"] == "mixed" for x in got) == name.startswith("mixed")
    # one commit row per token and every forward counted once
    assert sum(x["commit"] for x in got) == sum(n for _, n in SPEC)
    plain = submission.build(ctx)
    run_all(plain, reqs)
    f = eng.trace.summary()["forwards"]
    assert sum(f.values()) < sum(plain.trace.summary()["forwards"].values())
    assert set(f) <= {"prefill", "decode", "mixed"}
    assert max(x["new"] for x in got if x["kind"] in ("mixed", "prefill")) == (256 if "c256" in name else 128)


def test_tainted_blocks_are_not_stored(ctx):
    reqs = make_reqs([(5, 30), (300, 3)])
    eng = submission.build(ctx, **setting("mixed"))
    seen = {}
    put = eng.prefix.put
    eng.prefix.put = lambda key, kv, row: seen.setdefault(key, True) and put(key, kv, row)
    run_all(eng, reqs)
    assert [x["kind"] for x in rows(eng) if x["req"] == reqs[1]["request_id"]][0] == "mixed"
    assert not seen  # its chunks ran with a decode row, so none of its blocks may be reused

def test_auto_follows_the_self_test(ctx, monkeypatch):
    ex = submission.executor(ctx)
    for ok in (True, False):
        monkeypatch.setattr(ex, "batch_ok", ok, raising=False)
        eng = submission.build(ctx, batched="auto")
        assert eng.batched == ok and eng.policy.batched == ok
    reqs = make_reqs(SPEC)
    v1 = submission.build(ctx)
    run_all(eng, reqs), run_all(v1, reqs)
    assert {x["kind"] for x in rows(eng)} <= {"prefill", "decode", "hit"}  #switched off means no shared forward

    # the self test itself: same rows pass, one changed bit fails
    ex = GraphExecutor(ctx.target)
    monkeypatch.setattr(ex, "decode_batch", lambda cs, ts: torch.stack([ex.decode(c, t).clone() for c, t in zip(cs, ts)]))
    assert self_test(ex)
    good = ex.decode_batch

    def one_off(cs, ts):
        out = good(cs, ts)
        if len(cs) == 8:
            out[7, 3] = torch.nextafter(out[7, 3], torch.tensor(99.0))
        return out
    monkeypatch.setattr(ex, "decode_batch", one_off)
    assert not self_test(ex)


def test_bits_script_on_cpu():
    m = tiny_qwen2()
    inputs = {"burst": make_reqs([(n, 2) for n in (30, 140, 400, 128, 260, 90, 33, 200)]), "pressure": make_reqs([(768, 2), (500, 2)])}
    rec = batch_bits.run(m, inputs, "cpu", 3, 1, kvs=(128,), pasts=(0, 256))
    assert rec["ties_go_to_lowest_id"] and set(rec["batched"]) == set(range(2, 9))
    assert all(t["compared"] == 3 * M and t["flips"] == 0 and t["max_abs"] < 1e-3 for M, t in rec["batched"].items())
    assert [(x["n"], x["chunk"]) for x in rec["mixed"]] == [(1, 128), (4, 128), (7, 128), (7, 256)]
    for x in rec["mixed"]:  # 3 prompts of 400, 768 and 500 tokens
        chunks = sum(-(-n // x["chunk"]) for n in (400, 768, 500))
        assert x["first_tokens"]["compared"] == 3 and x["decode_rows"]["compared"] == chunks * x["n"]
        assert x["decode_rows"]["max_abs"] < 1e-3 and x["first_tokens"]["flips"] == 0
    c = rec["costs"]
    assert len(c["batch"]) == 8 and len(c["mixed"]) == 2 * 3 * 3 and len(c["chunk_alone"]) == 2

def test_cost_of_shared_forwards():
    # the simulator reads the measured points back and draws straight lines between them
    rec = json.loads((ROOT / "results" / "costs" / "colab_costs.json").read_text())
    ms = lambda **at: 10 + at.get("n", 0) + at.get("kv", 0) / 100 + at.get("past", 0) / 50 + at.get("new", 0) / 4
    rec["partb"] = {"batch": [dict(n=n, kv=k, wall_ms=ms(n=n, kv=k)) for n in range(1, 9) for k in (128, 384)],
                    "mixed": [dict(n=n, past=p, new=c, wall_ms=ms(n=n, past=p, new=c))
                              for n in (1, 4, 7) for p in (0, 128, 640) for c in (64, 128, 256)]}
    c = Costs(rec, decode_path="graph")
    assert c.shared("batch", kv=200, n=5) == pytest.approx(ms(n=5, kv=200))
    assert c.shared("mixed", past=384, new=200, n=3) == pytest.approx(ms(past=384, new=200, n=3))
    assert c.shared("mixed", past=700, new=20, n=7) == pytest.approx(ms(past=640, new=64, n=7))  #flat outside

    # inside the simulated engine: a mixed forward moves the clock once and gives everyone a token
    clock = SimClock()
    ex = SimExecutor(c, clock)
    a, b, d = ex.new_cache(), ex.new_cache(), ex.new_cache()
    b.n, d.n = 100, 300
    assert ex.mixed(a, [0] * 256, [b, d], [1, 1]).shape == (3, 16)
    assert clock.ms == pytest.approx(ms(past=0, new=256, n=2)) and (a.n, b.n, d.n) == (256, 101, 301)
    ex.decode_batch([b, d], [1, 1])
    assert clock.ms == pytest.approx(ms(past=0, new=256, n=2) + ms(n=2, kv=201))
