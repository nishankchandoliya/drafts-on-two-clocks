# quick synthetic traces: inside the envelope, the same for the same seed and exact on the tiny qwen2
from types import SimpleNamespace

from tiny_model import tiny_qwen2

from bench.run_practice import make_factories
from bench.synthetic import check, make_traces


def test_traces_stay_in_the_envelope():
    traces = make_traces(40, seed=1, vocab=256)
    assert traces == make_traces(40, seed=1, vocab=256)
    for tr in traces:
        reqs = tr["requests"]
        assert all(1 <= len(r["prompt_ids"]) <= 768 and 1 <= r["output_tokens"] <= 64 for r in reqs)
        assert all(0 <= t < 256 for r in reqs for t in r["prompt_ids"])
        assert len({r["request_id"] for r in reqs}) == len(reqs)
        if tr["kind"] == "pressure":
            steady = [r for r in reqs if r["steady"]]
            assert len(steady) == 4 and all(r["arrival_ms"] == 0 and r["output_tokens"] >= 12 for r in steady)
            assert 5 <= len(reqs) <= 16
        else:
            assert 1 <= len(reqs) <= 16 and "steady" not in reqs[0]

    #the prefix cache gets work: identical prompts and prompts that share whole blocks
    prompts = [tuple(r["prompt_ids"]) for tr in traces for r in tr["requests"]]
    assert len(set(prompts)) < len(prompts)
    blocks = [p[:128] for p in prompts if len(p) >= 128]
    assert len(set(blocks)) < len(blocks)


def test_check_on_cpu():
    m = tiny_qwen2()
    ctx = SimpleNamespace(target=m, device="cpu", eos_id=0, max_active=8)
    traces = make_traces(4, seed=2, vocab=256)
    rows = check(m, traces, make_factories(ctx, ["optimized", "ablation"]), "cpu", 256, log=lambda s: None)
    assert all(row[v]["exact"] for row in rows for v in ("optimized", "ablation"))
    assert sum(row["optimized"]["prefix_hit_tokens"] for row in rows) > 0
    assert all(row["ablation"]["prefix_hit_tokens"] == row["optimized"]["prefix_hit_tokens"] for row in rows)
