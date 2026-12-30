# guard, draft tokens, twins and pipelining: the tokens stay the oracle's, also when the forwards lie
import copy
from types import SimpleNamespace

import pytest
import torch
from test_baseline import make_reqs
from tiny_model import run_all, tiny_qwen2

import submission
from engine.config import setting
from engine.core import Engine
from engine.draft import ModelDraft, PromptLookup
from engine.executor import GraphExecutor
from engine.guard import Guard, margins
from engine.kvcache import PrefixCache
from engine.pipeline import PipeEngine
from engine.policy import BaselineOrderPolicy, TwoClockPolicy
from engine.trace import KEYS
from reference.oracle import oracle_tokens

SPEC = [(130, 12), (7, 20), (300, 9), (128, 5), (64, 16), (256, 1), (90, 24), (200, 6), (150, 8), (300, 7)]


@pytest.fixture(scope="module")
def ctx():
    return SimpleNamespace(target=tiny_qwen2(), draft=tiny_qwen2(seed=3), device="cpu", eos_id=0, max_active=8)

def rows(eng):
    return [dict(zip(KEYS, x)) for x in eng.trace.rows]

def loops(spec):
    # prompts that repeat a short piece, so the lookup has something to find
    reqs = make_reqs(spec)
    for i, r in enumerate(reqs):
        r["prompt_ids"] = [(5 + 7 * i + j % (3 + i)) % 256 for j in range(len(r["prompt_ids"]))]
    return reqs


def test_margins():
    x = torch.tensor([[1.0, 5.0, 4.984375, 0.0], [3.0, 3.0, 1.0, 0.0]], dtype=torch.float16)
    got = margins(x)
    assert got[0] == (1, 4.0) and got[1][1] == 0  # one step at 5.0 is 2 ** -8
    assert margins(torch.tensor([[-1.0, -9.0]], dtype=torch.float16))[0] == (0, 8 / 2 ** -10)


class Shaky(GraphExecutor):
    """Class G forwards that are really off: a logit moves by up to 0.2 and the new K and V move a bit. The best
    logit loses and the second one wins, so every margin under 0.4 flips. A T4 does the same, only smaller"""

    def shake(self, rows, caches, new):
        for c, k in zip(caches, new):
            for l in c.layers:
                l.keys = torch.cat([l.keys[:, :, :-k], l.keys[:, :, -k:] * 1.0005], dim=2)
        rows, (v, i) = rows.clone(), torch.topk(rows, 2)
        for row, a, b in zip(rows, v.tolist(), i.tolist()):
            if a[0] - a[1] < 0.4:
                row[b[0]] -= 0.2
                row[b[1]] += 0.2
        return rows

    def decode_batch(self, caches, tokens):
        return self.shake(super().decode_batch(caches, tokens), caches, [1] * len(caches))

    def mixed(self, cache, ids, caches, tokens):
        return self.shake(super().mixed(cache, ids, caches, tokens), [cache, *caches], [len(ids)] + [1] * len(caches))

    def verify(self, cache, tokens):
        return self.shake(super().verify(cache, tokens), [cache], [len(tokens)])


STEPS = 0.41 * 2 ** 24  # in fp32 at a top logit under 1. a bit more than the noise can move a margin


@pytest.mark.parametrize("kw", [dict(batched=True), dict(batched=True, mixed=128), dict(drafts=7)], ids=["batched", "mixed", "lookup"])
def test_guard_gives_the_oracle_back(ctx, kw):
    reqs = loops(SPEC) if "drafts" in kw else make_reqs(SPEC)
    want = oracle_tokens(ctx.target, reqs, "cpu")
    out = {}
    for steps in (0, STEPS):
        ex = Shaky(ctx.target)
        k = dict(kw)
        policy = TwoClockPolicy(210, batched=k.get("batched", False), mixed=bool(k.get("mixed"))) if "batched" in k else BaselineOrderPolicy()
        if "drafts" in k:
            k["drafts"] = PromptLookup(7)
        eng = Engine(ex, policy, prefix=PrefixCache(), guard=Guard(steps) if steps else None, **k)
        out[steps], per_step = run_all(eng, reqs)
        assert max(n for s in per_step for n in s.values()) <= 8
        if not steps:
            continue
        c = eng.trace.counts
        assert c["guard_events"] == len(eng.trace.events) > 0 and c["guard_slips"] == 0
        assert c["guard_checked"] > 0 or "drafts" in kw  # there it stops at the first token of a forward most of the time
        assert all(e["margin"] <= steps for e in eng.trace.events)
        # a replay runs alone in the oracle's shape and ends with the token that was held back
        n = sum(x["reason"] == "replay" for x in rows(eng))
        assert n == c["replay_forwards"] and all(x["kind"] in ("prefill", "decode", "hit") for x in rows(eng) if x["reason"] == "replay")
        assert sum(x["commit"] for x in rows(eng)) == sum(r["output_tokens"] for r in reqs)
    assert out[STEPS] == want and out[0] != want  #without the guard the noise really flips tokens


def test_clean_part_and_replay(ctx):
    # one request by hand: 3 tokens from class G forwards, then a close call
    r_in = make_reqs([(140, 8)])[0]
    want = oracle_tokens(ctx.target, [r_in], "cpu")[r_in["request_id"]]
    eng = Engine(GraphExecutor(ctx.target), BaselineOrderPolicy(), guard=Guard(6))
    got = []
    emit = lambda rid, t: got.append(t)
    a = dict(r_in, arrival_ms=0)
    eng.step([a], emit), eng.step([], emit), eng.step([], emit)
    r = eng.active[0]
    assert (r.done, r.fed, r.clean, len(got)) == (140, 1, 141, 2) and not r.tainted()
    for _ in range(3):  # three forwards that count as class G (the bits are fine here)
        row = eng.ex.decode(r.cache, r.out[r.fed]).clone()
        r.fed += 1
        eng.give(r, eng.guard.keep(eng, r, row[None], [None])[0], emit)
    assert r.tainted() and r.clean == 141 and r.kv() == 144 and got == want[:5]
    row[torch.topk(row, 2).indices] = row.max()  #a tie is always too close
    assert eng.guard.keep(eng, r, row[None], [None]) == []
    assert r.replay and (r.done, r.fed, r.kv(), r.cache.get_seq_length()) == (140, 1, 141, 141)
    assert eng.trace.events[0]["forwards"] == 4 and eng.trace.events[0]["token"] == 5
    n = len(eng.trace.rows)
    while len(got) < 8:
        eng.step([], emit)
    assert got == want and [x["reason"] for x in rows(eng)[n:]] == ["replay"] * 4 + ["round"] * 2
    assert [x["commit"] for x in rows(eng)[n:]] == [0, 0, 0, 1, 1, 1] and eng.trace.counts["guard_checked"] == 3


def test_lookup_proposals():
    look, eng = PromptLookup(4), SimpleNamespace(given={"a": 0})
    r = SimpleNamespace(rid="a", prompt=[1, 2, 3, 4, 5, 9, 2, 3], n_prompt=8, out=[], n_out=20, draft=None)
    r.out = [4]
    assert look.propose(r, eng) == [5, 9, 2, 3]  # 2 3 4 was there before
    r.out = [4, 7]
    assert look.propose(r, eng) == []  # 7 is new
    r.out = [4, 7, 7]
    assert look.propose(r, eng) == [7, 7, 7, 7]  #its own guesses go on past the end
    look.learn(r, 4, 0)
    assert look.propose(r, eng) == []  # one miss: a match of a single token is not enough any more
    r.out = [4, 7, 7, 3, 4, 5]
    assert look.propose(r, eng) == [9, 2, 3, 4]  # 3 4 5
    r.n_out = 8
    assert look.propose(r, eng) == [9]  #the last token always comes from the target
    eng.given["a"] = 7
    assert look.propose(r, eng) == []


@pytest.mark.parametrize("name", ["optimized+lookup", "optimized+lookup+guard", "v1+lookup3+guard", "optimized+draft", "optimized+draft+guard"])
def test_engine_with_drafts(ctx, name):
    # the tiny model in fp32 has wide margins, so its tokens are right without the guard too
    reqs = loops(SPEC)
    eng = submission.build(ctx, **setting(name))
    toks, per_step = run_all(eng, reqs)
    assert toks == oracle_tokens(ctx.target, reqs, "cpu")
    assert max(n for s in per_step for n in s.values()) <= 8
    got, c = rows(eng), eng.trace.counts
    ver = [x for x in got if x["kind"] == "verify"]
    assert ver and c["drafted"] == sum(x["new"] - 1 for x in ver) and sum(x["commit"] for x in got) == sum(n for _, n in SPEC)
    if "lookup" in name:
        assert c["accepted"] > 0 and sum(x["commit"] > 1 for x in ver) > 0
        plain = submission.make_engine(ctx, "optimized")
        run_all(plain, reqs)
        assert len(got) < len(rows(plain))

@pytest.mark.parametrize("name", ["optimized", "ablation", "optimized+pipe", "optimized+lookup+guard", "optimized+draft+guard", "batched+guard", "mixed+guard"])
def test_very_short_prompts(ctx, name):
    #one stream alone starts to draft right after its first token
    for spec in ([(1, 9)], [(2, 9)], [(1, 12), (3, 7), (2, 1), (1, 20)]):
        reqs = make_reqs(spec)
        assert run_all(submission.build(ctx, **setting(name)), reqs)[0] == oracle_tokens(ctx.target, reqs, "cpu")

def test_model_draft_keeps_its_cache_in_step(ctx):
    # a draft model with the target's own weights must be right every time
    drafts = ModelDraft(GraphExecutor(ctx.target), 5)
    eng = Engine(GraphExecutor(ctx.target), BaselineOrderPolicy(), drafts=drafts)
    reqs = make_reqs([(140, 30)])
    seen, real = [], drafts.propose

    def spy(r, e):
        out = real(r, e)
        if r.draft:
            seen.append((r.draft.n, r.draft.cache.get_seq_length(), r.n_prompt + len(r.out) + max(0, len(out) - 1)))
        return out
    drafts.propose = spy
    toks, _ = run_all(eng, reqs)
    assert toks == oracle_tokens(ctx.target, reqs, "cpu")
    c = eng.trace.counts
    assert c["accepted"] == c["drafted"] > 20 and all(a == b == n for a, b, n in seen)
    assert len([x for x in rows(eng) if x["kind"] == "verify"]) == 5  # 29 tokens after the first one, 6 per forward


@pytest.mark.parametrize("name", ["optimized+twins", "v1+twins", "optimized+pipe+twins"])
def test_twins(ctx, name):
    reqs = make_reqs([(130, 6), (40, 30), (130, 12), (40, 8), (130, 3), (300, 9), (40, 31), (300, 2), (130, 12), (300, 9), (40, 1)])
    first = {}
    for r in reqs:
        r["prompt_ids"] = first.setdefault(len(r["prompt_ids"]), r["prompt_ids"])
    eng = submission.build(ctx, **setting(name))
    toks, per_step = run_all(eng, reqs)
    assert toks == oracle_tokens(ctx.target, reqs, "cpu")
    assert max(n for s in per_step for n in s.values()) <= 8 and eng.trace.counts["twin_hits"] > 40
    chunks = [x for x in rows(eng) if x["kind"] == "prefill"]
    assert sum(x["new"] for x in chunks) == 130 + 40 + 300  # every prompt runs once


@pytest.mark.parametrize("chunks", ["all", "full", False])
def test_pipeline(ctx, chunks):
    reqs = make_reqs(SPEC)
    reqs[9]["prompt_ids"] = list(reqs[2]["prompt_ids"])
    reqs[8]["prompt_ids"] = reqs[2]["prompt_ids"][:128]  # a full hit
    want = oracle_tokens(ctx.target, reqs, "cpu")
    eng = submission.build(ctx, scheduler=False, chunk_graphs=chunks, pipeline=True)
    assert type(eng) is PipeEngine
    toks, per_step = run_all(eng, reqs)
    assert toks == want and eng.flying is None and not eng.active
    plain = submission.build(ctx, scheduler=False, chunk_graphs=chunks)
    run_all(plain, reqs)
    a, b = eng.trace.summary(), plain.trace.summary()
    assert a["forwards"] == b["forwards"] and a["full_hits"] == b["full_hits"] == 1  # the same work
    fw = [x for x in rows(eng) if x["kind"] != "hit"]
    assert all(x["end"] <= y["start"] for x, y in zip(fw, fw[1:]))  # one after the other on the gpu

def test_pipeline_reads_the_token_on_the_device(ctx):
    # one stream alone: every decode gets its token as a tensor before the cpu knows it
    eng = submission.build(ctx, **setting("optimized+pipe"))
    seen, real = [], eng.ex
    eng.ex = SimpleNamespace(new_cache=real.new_cache, prefill_graph=real.prefill_graph, has_graph=real.has_graph, device=real.device, block=real.block,
                             decode=lambda c, t: seen.append(torch.is_tensor(t)) or real.decode(c, t))
    reqs = make_reqs([(20, 6)])
    toks, per_step = run_all(eng, reqs)
    assert toks == oracle_tokens(ctx.target, reqs, "cpu") and seen == [True] * 5
    assert sum(per_step[0].values()) == 0 and len(per_step) == 7  #the first step only launches


def test_chunk_cost_with_graphs(ctx):
    # on a gpu a full chunk is only queued: the cpu goes on after 10 ms, the gpu needs 28. the check has to use 28
    t = SimpleNamespace(ms=0.0, free=0.0)
    real = GraphExecutor(ctx.target)

    def wait(ms):
        t.ms = t.free = max(t.ms, t.free) + ms

    def queue(c, ids):
        t.free = max(t.ms, t.free) + 28
        t.ms += 10
        return real.prefill_graph(c, ids)
    ex = SimpleNamespace(new_cache=real.new_cache, device=real.device, prefill_graph=queue,
                         prefill=lambda c, ids: wait(40) or real.prefill(c, ids), decode=lambda c, x: wait(20) or real.decode(c, x))
    pol = TwoClockPolicy(150)
    eng = Engine(ex, pol, chunk_graphs="full", clock=lambda: t.ms / 1000)
    reqs = make_reqs([(9, 60), (9, 60), (700, 3), (690, 3), (500, 3)])
    want, got, ends = oracle_tokens(ctx.target, reqs, "cpu"), {r["request_id"]: [] for r in reqs}, {r["request_id"]: [] for r in reqs}

    def emit(rid, tok):
        got[rid].append(tok)
        ends[rid].append(t.ms)
    eng.step(reqs[:2], emit)
    for i in range(400):
        eng.step(reqs[2:] if i == 9 else [], emit)
    assert got == want
    assert all(abs(x - 0.028) < 1e-6 or abs(x - 0.040) < 1e-6 for x in pol.last["prefill"])
    gap = max(b - a for r in reqs[:2] for a, b in zip(ends[r["request_id"]], ends[r["request_id"]][1:]))
    assert 100 < gap <= 150 + 12  # a chunk that turns out to be a slow short one is the only surprise


def test_cut_and_copy(ctx):
    ex = GraphExecutor(ctx.target)
    c = ex.new_cache()
    ids = torch.arange(50) % 256
    ex.prefill(c, ids[:30])
    keep = copy.deepcopy(c)
    twin = ex.copy(c)
    ex.verify(c, [1, 2, 3])
    ex.cut(c, 30)
    for a in (c, twin):
        assert a.get_seq_length() == 30
        assert all(torch.equal(x.keys, y.keys) and torch.equal(x.values, y.values) for x, y in zip(a.layers, keep.layers))
        assert torch.equal(ex.decode(a, 7), ex.decode(copy.deepcopy(keep), 7))
