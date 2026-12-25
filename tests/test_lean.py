# lean decode forward vs model(...) on the tiny qwen2 (cpu). every check compares raw bits
import copy

import pytest
import torch
from tiny_model import tiny_qwen2

from audit.common import compare
from engine.lean import Lean, rope_table
from reference.oracle import CHUNK, decode_one, new_cache, pick, prefill_chunk
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

LENS = (1, 5, 127, 128, 129, 300)  #chunk edges and a few chunks


def prefilled(model, n, seed=0):
    g = torch.Generator().manual_seed(seed + n)
    ids = torch.randint(0, model.config.vocab_size, (n,), generator=g)
    cache = new_cache(model)
    for s in range(0, n, CHUNK):
        row = prefill_chunk(model, cache, ids[s:s + CHUNK])
    return cache, pick(row)

def same_cache(a, b):
    return all(compare(x.keys, y.keys)["equal"] and compare(x.values, y.values)["equal"]
               for x, y in zip(a.layers, b.layers))

@pytest.fixture(scope="module", params=[torch.float32, torch.float16], ids=["fp32", "fp16"])
def model(request):
    return tiny_qwen2().to(request.param)



def test_rope_table_rows(model):
    # one call for all positions must give the bits of a one position call (what decode does)
    cos, sin = rope_table(model, 1024)
    x = torch.zeros(1, 1, model.config.hidden_size, dtype=model.dtype)
    for p in range(1024):
        c, s = model.model.rotary_emb(x, torch.tensor([[p]]))
        assert compare(c, cos[:, p:p + 1])["equal"] and compare(s, sin[:, p:p + 1])["equal"], p

def test_lean_equals_model(model):
    lean = Lean(model)
    steps = 0
    for n in LENS:
        c1, tok = prefilled(model, n)
        c2 = copy.deepcopy(c1)
        for i in range(40):
            r1 = decode_one(model, c1, tok, "cpu")
            r2 = lean.decode(c2, tok)
            assert compare(r1, r2)["equal"], f"prompt {n} step {i}"
            tok = pick(r1)
            steps += 1
        assert c2.get_seq_length() == n + 40
        assert same_cache(c1, c2), f"kv differs after prompt {n}"
    assert steps == 240

def test_mixed_paths_share_one_cache(model):
    # model steps and lean steps on the same cache object, the request can switch any time
    lean = Lean(model)
    c1, tok = prefilled(model, 129)
    c2 = copy.deepcopy(c1)
    t1 = t2 = tok
    for i in range(12):
        r1 = decode_one(model, c1, t1, "cpu")
        r2 = lean.decode(c2, t2) if i % 3 else decode_one(model, c2, t2, "cpu")
        assert compare(r1, r2)["equal"], i
        t1, t2 = pick(r1), pick(r2)
    assert same_cache(c1, c2)


def test_table_grows(model):
    lean = Lean(model, n=8)
    c1, tok = prefilled(model, 5)
    c2 = copy.deepcopy(c1)
    for _ in range(10):  # positions 5 to 14, the table has to grow on the way
        r1 = decode_one(model, c1, tok, "cpu")
        assert compare(r1, lean.decode(c2, tok))["equal"]
        tok = pick(r1)
    assert lean.cos.shape[1] >= 15



def test_attention_call_same_as_model(model):
    # spy on the registry entry: both paths must reach the same function with the same tensors
    key = model.config._attn_implementation
    orig = ALL_ATTENTION_FUNCTIONS[key]
    calls = {"model": [], "lean": []}
    who = ["model"]

    def spy(module, q, k, v, mask, **kw):
        calls[who[0]].append((module.layer_idx, q.clone(), k.clone(), v.clone(), mask, kw,
                              [x.stride() for x in (q, k, v)]))
        return orig(module, q, k, v, mask, **kw)

    c1, tok = prefilled(model, 129)
    c2 = copy.deepcopy(c1)
    ALL_ATTENTION_FUNCTIONS[key] = spy
    try:
        decode_one(model, c1, tok, "cpu")
        who[0] = "lean"
        Lean(model).decode(c2, tok)
    finally:
        ALL_ATTENTION_FUNCTIONS[key] = orig

    assert len(calls["model"]) == len(calls["lean"]) == model.config.num_hidden_layers
    for a, b in zip(calls["model"], calls["lean"]):
        assert a[0] == b[0] and a[4] is None and b[4] is None
        assert all(compare(x, y)["equal"] for x, y in zip(a[1:4], b[1:4]))
        # same strides too, so a gpu picks the same sdpa kernel for both (stride rules are the same on cpu and cuda)
        assert a[6] == b[6]
        extra = set(a[5]) - set(b[5])
        assert extra == {"position_ids", "use_cache"} and all(a[5][k] == b[5][k] for k in b[5])
        #the two extra arguments change nothing in the output
        att = model.model.layers[a[0]].self_attn
        o1, _ = orig(att, a[1], a[2], a[3], None, **a[5])
        o2, _ = orig(att, b[1], b[2], b[3], None, **b[5])
        assert compare(o1, o2)["equal"]

def test_wrong_position_is_caught(model):
    # the bit test has to be able to fail: cos and sin of the next position change the logits
    lean = Lean(model)
    c1, tok = prefilled(model, 129)
    c2 = copy.deepcopy(c1)
    r1 = decode_one(model, c1, tok, "cpu")
    real = lean.rope
    lean.rope = lambda p: real(p + 1)
    assert not compare(r1, lean.decode(c2, tok))["equal"]


def test_audit_script_counts(model):
    from audit import lean_bitwise
    reqs = [{"request_id": "a", "prompt_ids": [3, 4, 5], "output_tokens": 2},
            {"request_id": "b", "prompt_ids": list(range(130)), "output_tokens": 2}]
    res = lean_bitwise.run(model, reqs, "cpu", steps=6)
    assert res["decode_steps"] == 12 and res["tokens_differ"] == 0
    assert res["logits"]["unequal"] == 0 and res["logits"]["compared"] == 12
    assert res["kv_cache"]["unequal"] == 0 and res["kv_cache"]["compared"] == 2 * 2 * 2  # prompts x layers x (k, v)
    assert res["rope_table"]["unequal"] == 0 and res["rope_table"]["compared"] == 2 * 1024
    assert res["prompts"]["b"]["kv_end"] == 136 and res["wall_ms"]["lean"]["n"] == 12


def test_audit_script_sees_a_broken_lean(model, monkeypatch):
    from audit import lean_bitwise

    class Off(Lean):
        def rope(self, p):
            return super().rope(p + 1)
    monkeypatch.setattr(lean_bitwise, "Lean", Off)
    res = lean_bitwise.run(model, [{"request_id": "a", "prompt_ids": [3, 4, 5], "output_tokens": 2}], "cpu", steps=3)
    assert res["logits"]["unequal"] == 3 and res["logits"]["first_unequal"] == "a step 0"
    assert res["kv_cache"]["unequal"] > 0
