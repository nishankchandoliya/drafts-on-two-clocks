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
    ptr = ex.logits.data_ptr()
    r2 = ex.decode(c, pick(r1))
    assert r2.data_ptr() == ex.logits.data_ptr() == ptr
    assert len(ex.hs) == model.config.num_hidden_layers + 1
    assert lean_bitwise.diagnose(model, ex, c, pick(r1)) == []  # every buffer equals an eager redo of the step

def test_table_grows(model):
    ex = GraphExecutor(model, n=8)
    c1, tok = prefilled(model, 5)
    c2 = copy.deepcopy(c1)
    for _ in range(10):
        r1 = decode_one(model, c1, tok, "cpu")
        assert compare(r1, ex.decode(c2, tok))["equal"]
        tok = pick(r1)
    assert ex.cos.shape[1] >= 15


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



@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs cuda")
def test_real_graphs_on_cuda():
    m = tiny_qwen2().to("cuda", torch.float16)
    ex = GraphExecutor(m)
    assert ex.graphs
    c1 = new_cache(m)
    prefill_chunk(m, c1, torch.arange(1, 140, device="cuda")[:128])
    c2 = copy.deepcopy(c1)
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
