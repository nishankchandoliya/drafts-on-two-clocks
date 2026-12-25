# cost table and simulator tests, all on made up costs (cpu only)
import pytest

from bench.env_check import load_inputs
from engine.costs import Costs
from sim.sim import simulate, step_ratios


def table(dec=lambda kv: 30 + 0.01 * kv, chunk=lambda n, p: 33 + 0.02 * n + 0.01 * p, argmax=0.5, step=0.0, commit=0.0):
    pasts = [0, 128, 256, 640]
    return {"decode": [{"kv": k, "wall_ms": dec(k)} for k in (1, 128, 512, 831)],
            "chunk": [{"new": n, "past": p, "mode": m, "wall_ms": chunk(n, p) + (0.3 if m == "all_rows" else 0)}
                      for p in pasts for n in (1, 16, 64, 128) for m in ("all_rows", "last_row")],
            "small": {"argmax_item": {"wall_ms": argmax}, "prompt_to_device_768": {"wall_ms": 0.0},
                      "new_cache": {"wall_ms": 0.0}},
            "driver": {"per_step_ms": step, "per_commit_ms": commit}}


def test_grid_and_fit_on_linear_costs():
    c, f = Costs(table()), Costs(table(), how="fit")
    for kv in (1, 300, 831):
        assert c.decode(kv) == pytest.approx(30 + 0.01 * kv)
        assert f.decode(kv) == pytest.approx(30 + 0.01 * kv)
    # straight lines between measured points give the exact value for a linear table
    assert c.chunk(100, 384, all_rows=False) == pytest.approx(33 + 2.0 + 3.84)
    assert c.chunk(100, 384) == pytest.approx(33 + 2.0 + 3.84 + 0.3)
    assert f.chunk(100, 384, all_rows=False) == pytest.approx(33 + 2.0 + 3.84)
    assert f.fits["decode"][1] < 1e-6  #max relative error of the fit
    # a one token forward is costed as a decode, whatever the mode
    assert c.forward(1, 200) == pytest.approx(c.decode(200))
    assert c.commit_ms == 0.5

def test_first_chunks_use_their_own_points():
    t = table(chunk=lambda n, p: 50.0 if p == 0 else 20.0)
    c = Costs(t)
    assert c.chunk(64, 0) == pytest.approx(50.3)
    assert c.chunk(64, 64) == pytest.approx(20.3)  # below the first later point it stays flat, no mix with past 0


def test_one_request_by_hand():
    # flat costs: decode 10 ms, chunk 20 ms, argmax 1 ms, driver 0.5 ms per step
    c = Costs(table(dec=lambda kv: 10.0, chunk=lambda n, p: 20.0, argmax=1.0, step=0.5))
    c.chunk = lambda n, p, all_rows=True: 20.0
    req = [{"request_id": "a", "arrival_ms": 0, "prompt_ids": [5] * 200, "output_tokens": 3}]
    trial, res, calls = simulate(c, req, pressure=False)
    # step 1: 0.5 + chunk 20. step 2: 0.5 + chunk 20 + argmax 1 = first token at 42
    #step 3 and 4: 0.5 + decode 10 + argmax 1 each
    assert trial["commit_ms"]["a"] == pytest.approx([42.0, 53.5, 65.0])
    assert [(n, p) for _, n, p, _ in calls] == [(128, 0), (72, 128), (1, 200), (1, 201)]

def test_late_release_sleeps():
    c = Costs(table())
    req = [{"request_id": "a", "arrival_ms": 500, "prompt_ids": [5] * 10, "output_tokens": 1}]
    trial, res, calls = simulate(c, req, pressure=False)
    assert trial["commit_ms"]["a"][0] == pytest.approx(500 + c.chunk(10, 0) + 0.5)


def test_public_traces_run_with_the_real_driver():
    data = load_inputs()
    c = Costs(table())
    for w in ("burst", "pressure"):
        trial, res, calls = simulate(c, data[w], w == "pressure")
        assert all(len(trial["token_ids"][r["request_id"]]) == r["output_tokens"] for r in data[w])
        if w == "pressure":
            assert res["trigger_ms"] is not None  #the long prompts waited for the 4th steady token
        # every prompt token is prefilled once and every token after the first is a decode
        # (public prompts are multiples of 128, so no chunk has a single token)
        n_decode = sum(1 for _, n, p, _ in calls if n == 1 and p > 0)
        assert n_decode == sum(r["output_tokens"] - 1 for r in data[w])
        assert sum(n for _, n, p, _ in calls if n > 1) == sum(len(r["prompt_ids"]) for r in data[w])


def test_step_noise():
    # a meta file whose steps took twice the simulated time gives ratios of 2
    c = Costs(table())
    reqs = [{"request_id": r, "arrival_ms": 0, "prompt_ids": [5] * n, "output_tokens": 4}
            for r, n in (("a", 200), ("b", 50), ("c", 300))]
    _, res, calls = simulate(c, reqs, pressure=False)
    meta = {"replays": [{"workload": "burst", "variant": "baseline", "round": 0,
                         "steps": [[a, a + 2 * (b - a), n, k] for a, b, n, k in res["steps"]]}]}
    ratios = step_ratios(c, reqs, False, meta, "burst")
    assert len(ratios) == len(res["steps"]) and all(x == pytest.approx(2.0) for x in ratios)

    # a round with another step sequence is left out
    meta["replays"][0]["steps"][0][3] += 1
    assert step_ratios(c, reqs, False, meta, "burst") == []
    #noise of 2 doubles every forward, same forwards because everything arrives at 0
    _, _, calls2 = simulate(c, reqs, pressure=False, noise=[2.0])
    assert [x[1:3] for x in calls2] == [x[1:3] for x in calls]
    assert sum(x[3] for x in calls2) == pytest.approx(2 * sum(x[3] for x in calls))


def test_profile_functions_on_tiny_model():
    # the measuring code itself, on the tiny cpu model: right points, positive times, cache put back
    import torch
    from tiny_model import tiny_qwen2
    from bench import profile_costs as pc
    model = tiny_qwen2()
    ids = torch.randint(0, 256, (832,))
    dec = pc.decode_points(model, ids, "cpu", 2, [1, 300])
    assert [r["kv"] for r in dec] == [1, 300] and all(r["wall_ms"] > 0 for r in dec)
    ch = pc.chunk_points(model, ids, "cpu", 2, [16, 128], [0, 640])
    assert len(ch) == 2 * 2 * 2 and {r["mode"] for r in ch} == {"all_rows", "last_row"}
    cache = pc.filled_cache(model, ids, 200)
    pc.cut_back(cache, 150)
    assert cache.get_seq_length() == 150
    rec = {"decode": dec, "chunk": ch, "small": pc.small_points(model, ids, "cpu", 2), "driver": pc.driver_points(2)}
    c = Costs(rec)
    assert c.forward(64, 300) > 0
    assert pc.queue_depth("cpu").startswith("skipped") and pc.profile_kernels(model, ids, "cpu").startswith("skipped")
