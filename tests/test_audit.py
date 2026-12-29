# audit helpers and T1 to T11 on the tiny qwen2 (cpu, fp32). graph capture needs cuda, so only its split check runs here
import random

import pytest
import torch
from tiny_model import FakeRows, tiny_qwen2

from audit import (plots, t1_determinism, t2_lm_head, t3_forward_args, t4_graphs, t5_kv_layout, t6_batch_rows,
                   t7_mixed_rows, t8_chunk_size, t9_verify, t10_margins, t11_padded_rows)
from audit.common import add, compare, tally, ulp_gap
from engine.executor import ROWS, rows_for


def test_compare_bits():
    a = torch.tensor([1.0, 2.0, 0.0], dtype=torch.float16)
    assert compare(a, a.clone())["equal"]
    b = a.clone()
    b[1] = 2.001953125  # next fp16 value after 2.0
    c = compare(a, b)
    assert c["n_diff"] == 1 and c["max_abs"] == pytest.approx(0.001953125)
    z = a.clone()
    z[2] = -0.0  # same value, other bits: a bit test must see it
    assert compare(a, z)["n_diff"] == 1 and compare(a, z)["max_abs"] == 0.0
    assert not compare(a, a.float())["equal"]
    t = tally()
    add(t, compare(a, b), "x")
    add(t, compare(a, a), "y")
    assert t["compared"] == 2 and t["unequal"] == 1 and t["first_unequal"] == "x"


@pytest.fixture(scope="module")
def model():
    return tiny_qwen2()


def reqs(vocab=256):
    rng = random.Random(5)
    spec = [("a", 5, 4), ("b", 130, 3), ("c", 300, 2), ("d", 1, 6)]
    return [{"request_id": k, "prompt_ids": [rng.randrange(vocab) for _ in range(n)], "output_tokens": o}
            for k, n, o in spec]


def test_t1_same_process(model):
    res = t1_determinism.run(model, reqs(), "cpu")
    assert res["pass"] and res["tokens_equal"]
    assert res["rows"] == 4 + 3 + 2 + 6  # one decision row per output token


def test_t2_counts_chunks(model):
    res = t2_lm_head.run(model, reqs(), "cpu")
    assert res["all_chunks"]["compared"] == 1 + 2 + 3 + 1
    assert res["final_chunks"]["compared"] == 4
    assert res["kv_cache"]["unequal"] == 0


def test_t3_variants_run(model):
    r = reqs()
    for x in r:
        x["request_id"] = "x_" + x["request_id"]  # t3 keeps synthetic ids
    res = t3_forward_args.run(model, r, "cpu")
    for k, v in {**res["variants"], **res["info"]}.items():
        # every forward of every request was compared: chunks + decodes
        if v["error"] is None:
            assert v["tally"]["compared"] == (1 + 3) + (2 + 2) + (3 + 1) + (1 + 5), k
    assert "kernels" not in res


def test_t4_split_matches_model(model):
    res = t4_graphs.run(model, reqs(), "cpu")
    assert res["samples"] >= 1
    assert res["split_vs_model_part_a"]["unequal"] == 0
    assert res["split_vs_model_part_b"]["unequal"] == 0
    assert res["pass"] is None  # graphs need cuda


def test_t5_counts_kinds(model):
    res = t5_kv_layout.run(model, reqs(), "cpu")
    # the tiny model has 2 layers, so both are checked. the 1 token prompt of d goes the decode path (q_len 1)
    assert res["first_chunk"]["compared"] == 3 * 2
    assert res["later_chunk"]["compared"] == (1 + 2) * 2
    assert res["decode"]["compared"] == (3 + 2 + 1 + 5 + 1) * 2
    assert res["strides"]["decode"]["view"][1] == 832 * 16  # tiny head size is 16


def test_attention_restored(model):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    assert ALL_ATTENTION_FUNCTIONS["sdpa"] is sdpa_attention_forward


# T6 to T10. the hand written steps (harness) must give the model's own bits, the rest are counts
def test_ulp_gap():
    h = lambda x: torch.tensor(x, dtype=torch.float16)
    assert ulp_gap(h(12.5), h(12.4921875)) == 1  # fp16 step between 8 and 16 is 2^-7
    assert ulp_gap(h(17.0), h(16.984375)) == 1  #between 16 and 32 the step is 2^-6
    assert ulp_gap(h(3.0), h(3.0)) == 0 and ulp_gap(h(0.0), h(-0.0)) == 0
    assert ulp_gap(h(1.0), h(-1.0)) == 2 * 15360


def test_t6_batch_rows(model):
    res = t6_batch_rows.run(model, reqs(), "cpu")
    assert res["harness_m1"]["compared"] == 4 and res["harness_m1"]["unequal"] == 0
    assert res["ops_checked"] == 2 * 9 + 2  # 9 ops per layer, final norm and lm_head
    assert res["per_m"][3]["compared"] == 3 * 20
    assert res["end_to_end"]["compared"] == 2 + 3 + 4
    assert res["pass"] in (True, False)


def test_t7_mixed_rows(model):
    res = t7_mixed_rows.run(model, reqs(), "cpu")
    assert res["chunk_from"] == "c" and res["decodes_from"] == ["a", "b", "d"]
    assert res["harness"]["compared"] == 1 + 3 and res["harness"]["unequal"] == 0
    assert res["decode_rows"]["compared"] == (1 + 2 + 3) * 20
    assert res["chunk_rows"]["compared"] == 3 * 20
    assert res["end_to_end_decode"]["compared"] == 1 + 2 + 3


def test_t8_counts(model):
    res = t8_chunk_size.run(model, reqs(), "cpu")
    assert res["requests"] == ["b", "c"]  # prompts longer than one chunk
    assert 128 not in res["first_token_logits"]
    for s in (16, 768):
        assert res["first_token_logits"][s]["compared"] == 2
        assert res["kv_cache"][s]["compared"] == 2 * 2 * 2  # prompts x layers x (keys, values)
        assert res["decode_logits_after"][s]["compared"] == 2 * t8_chunk_size.N_DECODE
    assert res["timing"] == "skipped, needs cuda"


def test_t9_counts(model):
    res = t9_verify.run(model, reqs(), "cpu")
    for k in (1, 7):
        assert res["by_k"][k]["compared"] == 4 * (k + 1)


def test_t11_padded_rows(model):
    # another kernel from 65 rows on: lengths up to 64 fit in 64 rows and the longer ones in 128
    kernel = lambda x: x * 3 + (1 if x.shape[1] > 64 else 0)
    x = torch.rand(1, 128, 4)
    good = t11_padded_rows.equal_rows(kernel, x)
    assert good[64] == [64] and good[1] == list(range(1, 65)) and good[65] == list(range(65, 129))
    assert t11_padded_rows.equal_rows(kernel, x, last_row=True) == good
    # the rows of the engine: every length has some, a shorter chunk never gets a graph that is too small
    assert [rows_for(n) for n in (17, 28, 50, 51, 52, 53, 100, 101, 105, 128)] == [27, 32, 50, 58, 52, 58, 100, 104, 128, 128]
    some = [n for n in range(1, 129) if rows_for(n)]
    assert sorted(set(range(1, 129)) - set(some)) == list(range(1, 17))
    assert all(n <= rows_for(n) <= 128 for n in some) and {rows_for(n) for n in some} == set(ROWS)
    assert t11_padded_rows.ranges([9, 3, 4, 5]) == "3-5, 9" and t11_padded_rows.ranges([]) == ""

    places = t11_padded_rows.pieces([{"prompt_ids": [1] * 300}, {"prompt_ids": [2] * 100}, {"prompt_ids": [3] * 256}], 3)
    assert [(p[0], past) for p, past in places] == [(1, 0), (1, 128), (3, 0)]

    # the real thing. wich lengths pass depends on the cpu, on a T4 all of them have to
    long = [{"request_id": "x", "prompt_ids": [(7 * i) % 250 for i in range(400)], "output_tokens": 1}]
    res = t11_padded_rows.run(model, long, "cpu")
    assert res["whole_chunks"]["compared"] == 3 * (127 - 16) and set(res["graphs"]) == set(ROWS)
    assert set(res["per_op"]) == {*t11_padded_rows.OPS, "mean in the norm", "lm_head"}
    assert res["pass"] == (res["whole_chunks"]["unequal"] == 0 and res["ops_differ"] == "")
    assert len(res["all_ops"]) == 128 and res["all_ops"][128] == "128"


def test_t10_margins(model):
    res = t10_margins.run(model, reqs(), "cpu")
    assert res["rows"] == 4 + 3 + 2 + 6
    assert all(m[2] >= 0 and m[3] >= 0 for m in res["margins"])
    assert [m[1] for m in res["margins"] if m[0] == "d"] == list(range(6))
    assert res["margins"][0][5] == t10_margins.pick(model(input_ids=torch.tensor([reqs()[0]["prompt_ids"]])).logits[0, -1])


def test_t10_tie_keeps_lowest_id():
    # fake model whose first row has a tie between ids 7 and 3: the stored top1 must be the oracle pick (3)
    row = [0.0] * 10
    row[7] = row[3] = 5.0
    fake = FakeRows([row, row], prompt_len=2)
    res = t10_margins.run(fake, [{"request_id": "t", "prompt_ids": [1, 2], "output_tokens": 1}], "cpu")
    assert res["margins"][0][2:4] == [0.0, 0] and res["margins"][0][5:] == [3, 7]


def test_flip_risk_math():
    # a made up audit record, only to check the p and q formulas
    rows = [["a", 0, 0.01, 1, 9.0, 1, 2], ["a", 1, 0.02, 2, 9.0, 1, 2], ["a", 2, 0.5, 64, 9.0, 1, 2],
            ["b", 0, 1.0, 128, 9.0, 1, 2], ["b", 1, 0.03, 3, 9.0, 1, 2]]
    zero = {"compared": 9, "unequal": 0, "max_abs": 0.0}
    rec = {"T2": {"final_chunks": {"compared": 2, "unequal": 1, "max_abs": 0.005}, "first_token_flips": []},
           "T6": {"end_to_end": zero, "end_to_end_flips": 0},
           "T9": {"by_k": {"1": {"compared": 4, "unequal": 2, "max_abs": 0.0125}}, "flips": {"1": 0}},
           "T10": {"margins": rows}}
    inputs = {"burst": [{"output_tokens": 3}] * 2, "pressure": [{"output_tokens": 5}]}
    t = {r["test"]: r for r in plots.risk(rec, inputs)}
    # all five margins count for p: 2 * 0.005 = 0.01 covers one of them, 2 * 0.0125 = 0.025 covers two
    assert t["T2"]["p_row"] == pytest.approx(1 / 5) and t["T2"]["q_burst"] == pytest.approx(0.8 ** 2)  # 2 first rows
    assert t["T6"]["class"] == "V" and t["T6"]["q_pressure"] == 1.0
    assert t["T9"]["p_row"] == pytest.approx(2 / 5) and t["T9"]["q_pressure"] == pytest.approx(0.6 ** 4)  #4 decode rows
    assert t["T9"]["class"] == "G"
