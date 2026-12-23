# audit helpers and T1 to T5 on the tiny qwen2 (cpu, fp32). graph capture needs cuda, so only its split check runs here
import random

import pytest
import torch
from tiny_model import tiny_qwen2

from audit import t1_determinism, t2_lm_head, t3_forward_args, t4_graphs, t5_kv_layout
from audit.common import add, compare, tally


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
