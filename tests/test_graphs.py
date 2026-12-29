# graph decode executor vs model(...). on cpu the same buffers and order run without capture,
# the real graphs need cuda (the cuda test at the end and audit/lean_bitwise.py --graphs on the T4)
import copy

import pytest
import torch
from tiny_model import tiny_qwen2

from audit import lean_bitwise
from audit.common import compare
from engine import executor
from engine.executor import GraphExecutor
from reference.oracle import CHUNK, decode_one, new_cache, pick, prefill_chunk, run_one

LENS = (1, 5, 127, 128, 129, 300)


def prefilled(model, n, seed=0):
    g = torch.Generator().manual_seed(seed + n)
    ids = torch.randint(0, model.config.vocab_size, (n,), generator=g)
    cache = new_cache(model)
    for s in range(0, n, CHUNK):
        row = prefill_chunk(model, cache, ids[s:s + CHUNK])
    return cache, pick(row)

@pytest.fixture(scope="module", params=[torch.float32, torch.float16], ids=["fp32", "fp16"])
def model(request):
    return tiny_qwen2().to(request.param)


def test_decode_equals_model(model):
    ex = GraphExecutor(model)
    assert not ex.graphs  #cpu
    for n in LENS:
        c1, tok = prefilled(model, n)
        c2 = copy.deepcopy(c1)
        for i in range(40):
            r1 = decode_one(model, c1, tok, "cpu")
            r2 = ex.decode(c2, tok)
            assert compare(r1, r2)["equal"], f"prompt {n} step {i}"
            tok = pick(r1)
        assert all(compare(a.keys, b.keys)["equal"] and compare(a.values, b.values)["equal"]
                   for a, b in zip(c1.layers, c2.layers))



def test_prefill_and_decode_give_oracle_tokens(model):
    ex = GraphExecutor(model)
    g = torch.Generator().manual_seed(3)
    for n, n_out in ((1, 6), (128, 1), (129, 5), (300, 4)):
        prompt = torch.randint(0, model.config.vocab_size, (n,), generator=g).tolist()
        cache = ex.new_cache()
        ids = torch.tensor(prompt)
        for s in range(0, n, CHUNK):
            row = ex.prefill(cache, ids[s:s + CHUNK])
        toks = [pick(row)]
        while len(toks) < n_out:
            toks.append(pick(ex.decode(cache, toks[-1])))
        assert toks == run_one(model, prompt, n_out, "cpu")

def test_fixed_buffers(model):
    # the row is a view of the same logits buffer every time and the chain of hidden buffers holds
    ex = GraphExecutor(model)
    c, tok = prefilled(model, 40)
    r1 = ex.decode(c, tok)
    ptr = ex.one.logits.data_ptr()
    r2 = ex.decode(c, pick(r1))
    assert r2.data_ptr() == ex.one.logits.data_ptr() == ptr
    assert len(ex.one.hs) == model.config.num_hidden_layers + 1
    assert lean_bitwise.diagnose(model, ex.one, c, [pick(r1)]) == []  # every buffer equals an eager redo of the step

def test_table_grows(model):
    ex = GraphExecutor(model, n=8)
    c1, tok = prefilled(model, 5)
    c2 = copy.deepcopy(c1)
    for _ in range(10):
        r1 = decode_one(model, c1, tok, "cpu")
        assert compare(r1, ex.decode(c2, tok))["equal"]
        tok = pick(r1)
    assert ex.cos.shape[1] >= 15



def test_full_chunk_equals_model(model):
    # all 128 rows and the whole KV after every chunk. the cache must never point into the graph buffers
    ex = GraphExecutor(model, n=8)  # the cos/sin table has to grow for the first chunk already
    chain = ex.build_chunk()
    g = torch.Generator().manual_seed(5)
    ids = torch.randint(0, model.config.vocab_size, (768,), generator=g)
    c1, c2 = new_cache(model), new_cache(model)
    for s in range(0, 768, CHUNK):
        want = model(input_ids=ids[None, s:s + CHUNK], past_key_values=c1, use_cache=True, logits_to_keep=0).logits
        row = ex.prefill_graph(c2, ids[s:s + CHUNK])
        assert compare(want, chain.logits)["equal"] and compare(row, want[0, -1])["equal"], f"past {s}"
        assert all(compare(a.keys, b.keys)["equal"] and compare(a.values, b.values)["equal"]
                   for a, b in zip(c1.layers, c2.layers))
        for i in (0, 1):  #a decode of another request in between uses its own buffers
            other, tok = prefilled(model, 9 + i)
            ex.decode(other, tok)
    mem = lambda t: t.untyped_storage().data_ptr()
    buffers = {mem(t) for out in ex.keep for t in out}
    assert not any(mem(t) in buffers for l in c2.layers for t in (l.keys, l.values))
    assert lean_bitwise.diagnose(model, chain, c2, ids[640:]) == []


def test_audit_with_graphs(model):
    reqs = [{"request_id": "a", "prompt_ids": [3, 4, 5], "output_tokens": 2},
            {"request_id": "b", "prompt_ids": list(range(130)), "output_tokens": 2}]
    res = lean_bitwise.run(model, reqs, "cpu", steps=6, graphs=True)
    assert res["decode_steps"] == 12 and res["logits"]["unequal"] == 0 and res["kv_cache"]["unequal"] == 0
    assert res["diagnosis"] is None and res["graphs"] is False and "graph" in res["wall_ms"]

def test_diagnosis_names_the_part(model, monkeypatch):
    # break part B of the last layer inside the executor only, the audit must say where
    real = executor.part_b
    last = model.config.num_hidden_layers - 1

    def bad(layer, h, attn):
        out = real(layer, h, attn)
        return out * 1.01 if layer.self_attn.layer_idx == last else out
    monkeypatch.setattr(executor, "part_b", bad)
    res = lean_bitwise.run(model, [{"request_id": "a", "prompt_ids": [3, 4, 5], "output_tokens": 2}], "cpu",
                           steps=3, graphs=True)
    assert res["logits"]["unequal"] == 3
    assert res["diagnosis"]["where"] == "a step 0"
    assert res["diagnosis"]["differs"][0] == f"layer {last} part B"



def test_audit_with_chunks(model, monkeypatch):
    reqs = [{"request_id": "a", "prompt_ids": list(range(200)), "output_tokens": 2},
            {"request_id": "b", "prompt_ids": [5] * 60, "output_tokens": 2}]
    res = lean_bitwise.run_chunks(model, reqs, "cpu", steps=3, extra=1)
    n, short = res["chunks"]["compared"], res["short_chunks"]["compared"]
    assert n >= 7 and res["rows"] == n * 128 and short >= 2
    assert res["after"]["compared"] == 5 * 3  #three decodes per prompt: a, b, one of 768 tokens and two random lengths
    assert not any(res[k]["unequal"] for k in ("chunks", "short_chunks", "after", "kv_cache")) and res["tokens_differ"] == 0
    assert sum(t["graph"]["n"] for t in res["short_wall_ms"].values()) == short and len(res["short_costs"]) == len(res["short_wall_ms"])
    assert [x["past"] for x in res["costs"]] == [0, 128, 256, 384, 512, 640] and res["diagnosis"] is None

    # break one projection for 128 rows only: the audit has to see it and to name the part
    real = executor.part_a

    def bad(layer, h, cos, sin):
        q, k, v = real(layer, h, cos, sin)
        return q, k * 1.01 if h.shape[1] == 128 and layer.self_attn.layer_idx == 1 else k, v
    monkeypatch.setattr(executor, "part_a", bad)
    monkeypatch.setattr(GraphExecutor, "same_bits", lambda self, n: True)  # without it that chain is not used at all
    res = lean_bitwise.run_chunks(model, reqs, "cpu", steps=3, extra=0)
    assert res["chunks"]["unequal"] == 1 and res["kv_cache"]["unequal"] and res["after"]["unequal"]
    assert res["diagnosis"] == {"where": "a chunk 0", "differs": ["layer 1 part A k", "layer 1 part B", "head"]}


def test_short_chunks_and_the_check(model, monkeypatch):
    # every length goes through the chain rows_for() names. a chain that fails the check at the start is not used
    ex = GraphExecutor(model)
    failed = set(ex.build_chunks())  #some cpus have other kernels for some sizes, then it does its job here
    assert set(ex.chunks) == set(executor.ROWS) and ex.build_chunks() == failed
    ids = torch.arange(200) % model.config.vocab_size
    for n in (1, 3, 6, 12, 16, 17, 40, 51, 100, 127):
        c1, c2 = new_cache(model), new_cache(model)
        for c in (c1, c2):
            prefill_chunk(model, c, ids[:9])
        want, row = prefill_chunk(model, c1, ids[9:9 + n]), ex.prefill_graph(c2, ids[9:9 + n])
        inside = row.data_ptr() in {c.logits[0, n - 1].data_ptr() for R, c in ex.chunks.items() if R >= n}
        assert inside == ex.has_graph(n) == (n > 16 and executor.rows_for(n) not in failed)
        assert torch.allclose(want, row, atol=1e-2) and c2.get_seq_length() == 9 + n

    real = executor.part_b
    monkeypatch.setattr(executor, "part_b", lambda layer, h, a: real(layer, h, a) * (1.01 if h.shape[1] in (32, 104) else 1))
    ex = GraphExecutor(model)
    assert ex.build_chunks() == failed | {32, 104}
    c = new_cache(model)
    row = ex.prefill_graph(c, ids[:30])  # falls back to the model
    assert compare(row, prefill_chunk(model, new_cache(model), ids[:30]))["equal"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs cuda")
def test_real_graphs_on_cuda():
    m = tiny_qwen2().to("cuda", torch.float16)
    ex = GraphExecutor(m)
    assert ex.graphs
    ex.build_chunk()
    c1, c2 = new_cache(m), new_cache(m)
    for s in (0, 128):
        ids = torch.arange(s, s + 128, device="cuda") % 256
        assert compare(prefill_chunk(m, c1, ids), ex.prefill_graph(c2, ids))["equal"]
    tok = 7
    for _ in range(30):
        r1 = decode_one(m, c1, tok, "cuda")
        assert compare(r1, ex.decode(c2, tok))["equal"]
        tok = pick(r1)

def test_decode_paths_in_the_cost_table():
    from bench import profile_costs as pc
    from engine.costs import Costs
    model = tiny_qwen2()
    ids = torch.randint(0, 256, (832,))
    paths = pc.decode_paths(model, ids, "cpu", 2, [1, 300])
    for name in ("model", "lean", "graph"):
        assert [r["kv"] for r in paths[name]] == [1, 300] and all(r["wall_ms"] > 0 for r in paths[name])
    assert paths["graphs"] is False and paths["profile_graph_kv384"].startswith("skipped")
    rec = {"decode": pc.decode_points(model, ids, "cpu", 2, [1, 300]), "decode_paths": paths,
           "chunk": pc.chunk_points(model, ids, "cpu", 2, [16, 128], [0, 128]),
           "small": pc.small_points(model, ids, "cpu", 2), "driver": pc.driver_points(2)}
    g = Costs(rec, decode_path="graph")
    assert g.decode(300) == pytest.approx(paths["graph"][1]["wall_ms"])
    assert Costs(rec).decode(300) == pytest.approx(rec["decode"][1]["wall_ms"])
