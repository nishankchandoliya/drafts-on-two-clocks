# exact prefix cache: which blocks get reused, that the tokens stay the oracle's in fp32 and fp16,
# copies only, eviction order and twins that arrive together
import random

import pytest
import torch
from tiny_model import run_all, tiny_qwen2

from engine.core import Engine
from engine.executor import GraphExecutor
from engine.kvcache import PrefixCache
from engine.policy import BaselineOrderPolicy, TwoClockPolicy
from engine.trace import KEYS
from reference.oracle import CHUNK, oracle_tokens

@pytest.fixture(scope="module", params=[torch.float32, torch.float16], ids=["fp32", "fp16"])
def model(request):
    return tiny_qwen2().to(request.param)

def req(rid, ids, n_out):
    return {"request_id": rid, "arrival_ms": 0, "prompt_ids": ids, "output_tokens": n_out}

def changed(ids, i):
    out = list(ids)
    out[i] = (out[i] + 1) % 256  # one token different, the rest the same
    return out

def hits(eng):
    # copied tokens per request and the requests whose first token came from a stored row
    rows = [dict(zip(KEYS, x)) for x in eng.trace.rows if x[4] == "hit"]
    got = {}
    for x in rows:
        got[x["req"]] = got.get(x["req"], 0) + x["new"]
    return got, {x["req"] for x in rows if x["commit"]}

g = random.Random(3)
A = [g.randrange(256) for _ in range(300)]  # 2 full blocks and 44 more tokens
B = [g.randrange(256) for _ in range(300)]

# (prompt, outputs, tokens we expect from the cache after A ran alone)
CASES = {
    "aligned": (A[:256] + B[:100], 3, 256),
    "nonaligned": (A[:200] + B[:50], 3, 128),     # block 1 leaves A at token 200
    "early": (changed(A, 5), 3, 0),               # one token changed in block 0: nothing to reuse
    "middle": (changed(A, 130), 3, 128),
    "last": (changed(A[:256], 255) + B[:20], 3, 128),  # the very last token of block 1
    "same": (A[:256], 3, 256),                    # the whole prompt is stored: full hit
    "one": (A[:128], 1, 128),                     #full hit with one output, done at admission
    "short": (A[:127], 2, 0),                     # a partial chunk is never reused
}


@pytest.mark.parametrize("policy", [BaselineOrderPolicy, lambda: TwoClockPolicy(5)], ids=["baseline-order", "two-clock"])
def test_reuse_cases(model, policy):
    first = [req("a", A, 4)]
    later = [req(k, ids, n) for k, (ids, n, _) in CASES.items() if k != "short"]  # 7 requests, all fit in the slots
    later.append(req("short", CASES["short"][0], 2))
    eng = Engine(GraphExecutor(model), policy(), prefix=PrefixCache())
    toks, _ = run_all(eng, first)
    toks2, per_step = run_all(eng, later)
    toks.update(toks2)
    assert toks == oracle_tokens(model, first + later, "cpu")

    got, full = hits(eng)
    assert got == {k: v[2] for k, v in CASES.items() if v[2]}
    assert full == {"same", "one"}
    assert per_step[0]["same"] >= 1 and per_step[0]["one"] == 1  # first token at admission, no forward needed
    assert max(n for s in per_step for n in s.values()) <= 2  #a hit and one forward in the same step at most
    c = eng.trace.counts
    assert c["prefix_hit_tokens"] == sum(v[2] for v in CASES.values()) and c["full_hits"] == 2
    assert c["twin_hits"] == 0
    assert "one" in eng.trace.reqs and "released" in eng.trace.reqs["one"]


def test_twins_in_flight(model):
    # identical prompts that arrive together: the second copies each block once the first one stored it
    reqs = [req("t1", A, 3), req("t2", A, 3), req("u1", A[:256], 2), req("u2", A[:256], 2)]
    eng = Engine(GraphExecutor(model), BaselineOrderPolicy(), prefix=PrefixCache())
    toks, _ = run_all(eng, reqs)
    assert toks == oracle_tokens(model, reqs, "cpu")
    got, full = hits(eng)
    # t1 computes blocks 0 and 1, the other three copy them. u1 and u2 are made of those two blocks only
    assert got == {"t2": 256, "u1": 256, "u2": 256} and full == {"u1", "u2"}
    n_prefill = sum(x[4] == "prefill" for x in eng.trace.rows)
    assert n_prefill == 4  #t1: 3 chunks, t2: only its partial chunk



def test_copies_only(model):
    ex = GraphExecutor(model)
    c1 = ex.new_cache()
    ids = torch.tensor(A[:256])
    ex.prefill(c1, ids[:CHUNK])
    ex.prefill(c1, ids[CHUNK:])
    kv = ex.block(c1, 1)
    c2 = ex.new_cache()
    ex.load(c2, ex.block(c1, 0))
    ex.load(c2, kv)
    for l1, l2 in zip(c1.layers, c2.layers):
        assert torch.equal(l1.keys, l2.keys) and torch.equal(l1.values, l2.values)
        ptrs = {t.untyped_storage().data_ptr() for t in (l1.keys, l2.keys, kv[0])}
        assert len(ptrs) == 3  # three buffers of their own: no view is shared
    keep = kv[0].clone()
    c2.layers[0].keys.add_(1)  # writing into one request's cache can not reach the stored block
    assert torch.equal(kv[0], keep)
    assert not torch.equal(c2.layers[0].keys, c1.layers[0].keys)


def test_eviction_takes_leaves_first():
    t = lambda: (torch.zeros(1), torch.zeros(1))
    pc = PrefixCache(cap=2)
    k0 = (None, (1,))
    k1 = (k0, (2,))  # block 1 hangs on block 0
    b0 = (None, (3,))
    pc.put(k0, t(), torch.zeros(2))
    pc.put(k1, t(), torch.zeros(2))
    pc.put(b0, t(), torch.zeros(2))
    assert pc.get(k1) is None  #the leaf went, not the block it hangs on
    assert pc.get(k0) is not None and pc.get(b0) is not None
    pc.put(k1, t(), torch.zeros(2))  # now b0 is the least recently used
    assert pc.get(b0) is None and pc.get(k0) is not None and pc.get(k1) is not None
    assert len(pc.blocks) == 2 and pc.mib() > 0


def test_small_cache_stays_exact(model):
    # a cap of one block basicly evicts all the time, that only costs hits
    reqs = [req("a", A, 3)] + [req(k, ids, n) for k, (ids, n, _) in CASES.items()]
    want = oracle_tokens(model, reqs, "cpu")
    counts = []
    for cap in (1, 200):
        eng = Engine(GraphExecutor(model), BaselineOrderPolicy(), prefix=PrefixCache(cap))
        toks, _ = run_all(eng, reqs)  # all 9 at once, one waits for a slot
        assert toks == want
        assert len(eng.prefix.blocks) <= cap
        counts.append(eng.trace.counts["prefix_hit_tokens"])
    assert counts[0] < counts[1]
