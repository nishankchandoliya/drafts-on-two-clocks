# envelope traces: inside the bounds of the brief, every case covered and the checks catch broken replays
# plus the scripts around them: the simulator run, the ablation list and the timeline
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from tiny_model import tiny_qwen2

from bench import plot_timeline, run_ablations, tables
from bench.driver import run_replay
from bench.envelope import COUNTS, EDGES, EOS, RELEASES, coverage, make_traces, worst_traces
from bench.run_envelope import finish, problems, run_trace, wrong_tokens
from bench.run_practice import make_factories
from engine.config import setting
from reference.oracle import oracle_tokens
from sim import envelope_sim

V1 = Path(__file__).resolve().parents[1] / "results" / "v1"


def in_bounds(tr, vocab):
    reqs = tr["requests"]
    assert (1 if tr["kind"] == "burst" else 5) <= len(reqs) <= 24
    assert len({r["request_id"] for r in reqs}) == len(reqs)
    for r in reqs:
        assert 1 <= len(r["prompt_ids"]) <= 768 and 1 <= r["output_tokens"] <= 64
        assert type(r["arrival_ms"]) is int and 0 <= r["arrival_ms"] <= 5000
        assert all(0 <= t < vocab for t in r["prompt_ids"])
    if tr["kind"] == "pressure":
        steady = [r for r in reqs if r["steady"]]
        assert len(steady) == 4 and all(r["arrival_ms"] == 0 and r["output_tokens"] >= 12 for r in steady)
        assert any(r["arrival_ms"] == 0 for r in reqs if not r["steady"])  # one comes with the trigger


def test_traces_cover_the_envelope():
    text = [(7 * i) % 50000 for i in range(9000)]
    traces = make_traces(32, 0, 151936, text)  # the set of the T4 run
    assert traces == make_traces(32, 0, 151936, text) and traces != make_traces(32, 1, 151936, text)
    for tr in traces + make_traces(200, 5, 256, eos=0) + worst_traces(0, 151936):
        in_bounds(tr, 151936)
    c = coverage(traces)
    want = [f"{k} {how}" for k in COUNTS for how in RELEASES] + [f"{k} count {n}" for k in COUNTS for n in COUNTS[k]]
    want += [f"prompt {n}" for n in EDGES] + ["output 1", "output 64", "prompt other", "more than 8 requests"]
    want += [f"content {x}" for x in ("text", "random", "special", "eos", "identical", "aligned", "nonaligned",
                                      "near-early", "near-middle", "near-last")]
    assert [x for x in want if not c.get(x)] == []

    eos = [r["prompt_ids"] for tr in traces for r in tr["requests"] if r["content"] == "eos" and len(r["prompt_ids"]) > 60]
    assert eos and all(EOS in p and p[-1] != EOS for p in eos)  #the prompt stops right before an EOS
    for tr in worst_traces():
        assert len(tr["requests"]) == 24 and len({tuple(r["prompt_ids"][:128]) for r in tr["requests"]}) == 24
        assert all(len(r["prompt_ids"]) == 768 and r["output_tokens"] == 64 for r in tr["requests"])


def test_problems_finds_broken_replays():
    m = tiny_qwen2()
    ctx = SimpleNamespace(target=m, device="cpu", eos_id=0, max_active=8)
    reqs = make_traces(3, 0, 256, eos=0)[2]["requests"]
    reqs = [dict(r, prompt_ids=r["prompt_ids"][:40], arrival_ms=0, output_tokens=12) for r in reqs]
    want = oracle_tokens(m, reqs, "cpu")
    res = run_replay(make_factories(ctx, ["optimized"])["optimized"](), reqs, False, vocab=256)
    assert problems(reqs, res, want) == [] and wrong_tokens(res, want) == {}
    k = reqs[0]["request_id"]

    def broken(change):
        x = copy.deepcopy({a: res[a] for a in ("tokens", "commits", "sched", "delivered", "steps")})
        change(x)
        return problems(reqs, x, want)
    assert "the oracle has" in broken(lambda x: x["tokens"][k].__setitem__(3, x["tokens"][k][3] ^ 1))[0]
    assert "expected 12" in broken(lambda x: (x["tokens"][k].pop(), x["commits"][k].pop()))[0]
    assert "go back" in broken(lambda x: x["commits"][k].reverse())[0]
    assert "first commit" in broken(lambda x: x["delivered"].__setitem__(k, x["commits"][k][0] + 1))[0]
    t = res["commits"][k][0]
    assert "commits in one step" in broken(lambda x: x["commits"].__setitem__(k, [t] * 12))[0]
    assert "the limit is" in problems(reqs, res, want, limit_ms=res["steps"][-1][1] - 1e-6)[0]


def test_run_trace_on_cpu():
    m = tiny_qwen2()
    ctx = SimpleNamespace(target=m, device="cpu", eos_id=0, max_active=8)
    names = ["baseline", "optimized", "ablation", "mixed"]
    out = []
    for i, tr in enumerate(make_traces(6, 3, 256, eos=0)):
        for r in tr["requests"]:
            r["arrival_ms"] //= 100  # no need to wait for real here
        out.append(run_trace(m, tr, make_factories(ctx, names), "cpu", 256, shift=i, eos=0))
    s = finish(out, names)
    assert s["ok"] and s["traces"] == 6 and all(s[v]["traces_with_problems"] == 0 for v in names)
    assert s["optimized"]["points"]["exact"] == 30 and s["optimized"]["wrong_requests"] == 0
    assert set(out[0]["variants"]) == set(names) and out[1]["variants"]["optimized"]["gap_p95"] > 0

    # one wrong request costs its trace the latency points. for an exact variant it also fails the run
    p = s["optimized"]["points"]
    out[0]["variants"]["optimized"]["wrong"] = {"r0": 0}
    out[0]["variants"]["optimized"]["problems"] = ["r0: token"]
    s = finish(out, names)
    assert not s["ok"] and s["optimized"]["points"]["burst"] < p["burst"] and s["optimized"]["points"]["exact"] < 30


def test_drafts_by_content():
    # the counts per kind of prompt add up to the engine's own counters. under a guard they are left out
    m = tiny_qwen2()
    ctx = SimpleNamespace(target=m, device="cpu", eos_id=0, max_active=8)
    tr = {"kind": "burst", "release": "zero", "name": "t", "requests": [
        {"request_id": f"r{i}", "arrival_ms": 0, "prompt_ids": [5, 9, 7] * 10, "output_tokens": 20, "content": c}
        for i, c in enumerate(["text", "text", "random"])]}
    names = ["optimized+lookup", "optimized+lookup+guard"]
    a, b = (run_trace(m, tr, make_factories(ctx, names), "cpu", 256, eos=0)["variants"][v] for v in names)
    sums = [sum(x) for x in zip(*a["drafts"].values())]
    assert set(a["drafts"]) <= {"text", "random"} and "drafts" not in b
    assert sums == [a["forwards"]["verify"], a["drafted"], a["accepted"]] and a["drafted"] > 0


def test_failed_replay_is_reported():
    m = tiny_qwen2()
    ctx = SimpleNamespace(target=m, device="cpu", eos_id=0, max_active=8)

    class Greedy:  # gives every request a token before it was admitted, the driver has to stop that
        active = []

        def step(self, arrivals, emit):
            for a in arrivals:
                for _ in range(9):
                    emit(a["request_id"], 1)
    tr = make_traces(1, 3, 256, eos=0)[0]
    f = {"baseline": make_factories(ctx, ["baseline"])["baseline"], "optimized": Greedy}
    for r in tr["requests"]:
        r["arrival_ms"] = 0
        r["output_tokens"] = 12
    row = run_trace(m, tr, f, "cpu", 256, eos=0)
    assert row["variants"]["baseline"]["problems"] == [] and row["variants"]["optimized"]["problems"][0].startswith("driver:")
    s = finish([row], ["baseline", "optimized"])
    assert not s["ok"] and s["optimized"]["points"]["total"] == 0

def test_simulated_envelope():
    names = ["v1", "v1-ablation", "v1+g60+n20+med"]
    envelope_sim.setup(names, None)
    traces = make_traces(12, 8, envelope_sim.VOCAB, eos=0)
    small = sorted(traces, key=lambda t: sum(len(r["prompt_ids"]) + 128 * r["output_tokens"] for r in t["requests"]))[:4]
    for tr in small:
        row = envelope_sim.one(tr)
        assert row["problems"] == [] and set(row["score"]) == set(names)
        assert all(0 <= x["points"] <= 20 and x["ratio"] > 0 for x in row["score"].values())
        assert row["times"]["baseline"]["end_ms"] < 90000 and sum(row["reasons"].values()) > 0

def test_simulated_chunk_graphs(tmp_path):
    # the simulator reads the chunk times from the bit test file. +chunks: only full chunks get cheaper
    f = tmp_path / "chunks.json"
    f.write_text(json.dumps({"costs": [{"past": p, "wall_ms": 20 + p / 128} for p in range(0, 768, 128)],
                             "short_costs": [{"rows": R, "wall_ms": 15 + R / 100} for R in (1, 50, 100)]}))
    envelope_sim.setup(["no-sched+chunks"], None, f)
    c = envelope_sim.W["graph"]
    assert c.full_chunk(256) == 22 and c.full_chunk(900) == 25 and c.chunk(128, 256) > 35
    ids = [[(7 * i + j) % 256 for i in range(n)] for j, n in enumerate((300, 256))]
    reqs = [dict(request_id=f"r{j}", arrival_ms=0, prompt_ids=p, output_tokens=2, steady=False) for j, p in enumerate(ids)]
    t = {}
    for v in ("no-sched", "no-sched+chunks", "optimized"):
        kw = dict(envelope_sim.engine_args(v), noise=None)
        _, res, eng = envelope_sim.simulate_engine(c, reqs, False, make_ex=envelope_sim.TinyExecutor, **kw)
        assert res["tokens"] == oracle_tokens(envelope_sim.TinyExecutor.model, reqs, "cpu")
        t[v] = [x[3] for x in eng.ex.calls if x[1] == 128], [x[3] for x in eng.ex.calls if x[1] == 44]
    assert t["no-sched+chunks"][0] == [20, 21, 20, 21] and min(t["no-sched"][0]) > 35
    assert t["no-sched"][1] == t["no-sched+chunks"][1] == [c.chunk(44, 256)]
    assert t["optimized"] == (t["no-sched+chunks"][0], [15.5])  # 44 tokens in the graphs with 50 rows
    row = envelope_sim.one(make_traces(1, 8, envelope_sim.VOCAB, eos=0)[0])
    assert row["problems"] == [] and set(row["score"]) == {"no-sched+chunks"}

    # a chunk without graphs costs a model chunk and the tiny model sees its tokens only once
    ex = envelope_sim.TinyExecutor(c, SimpleNamespace(ms=0, add=lambda ms: None))
    cache = ex.new_cache()
    ex.prefill_graph(cache, torch.tensor(ids[0][:10]))
    assert cache.n == cache.kv.get_seq_length() == 10 and ex.calls[0][3] == c.chunk(10, 0)


def test_ablation_settings():
    assert all(setting(v)["gap_ms"] == g for g, v in run_ablations.SWEEP.items())
    for names in (run_ablations.SETTINGS, run_ablations.CHUNKS, run_ablations.ENGINE):
        assert names[0] == "baseline" and len(set(names)) == len(names) and all(setting(v) for v in names[1:])
    assert [setting(v)["chunk_graphs"] for v in run_ablations.CHUNKS[1:]] == [False] * 2 + ["full"] * 7


def test_timeline_finds_the_scored_gap():
    # the longest wait in the trace file is the worst gap that practice.json gives, for every replay
    trials = json.loads((V1 / "practice.json").read_text())["workloads"]["pressure"]
    steady = plot_timeline.steady_ids("pressure")
    assert len(steady) == 4
    assert set(envelope_sim.V1_NAMES.values()) == set(trials)  # the names the simulator looks up in the same file
    for v in ("optimized", "ablation"):
        for rnd in range(3):
            fw, summ = plot_timeline.load(V1 / "practice_traces.jsonl", "pressure", v, rnd)
            g = plot_timeline.worst_gap(fw, steady)
            com = trials[v]["trials"][rnd]["commit_ms"]
            assert abs(g["gap_ms"] - max(b - a for k in steady for a, b in zip(com[k], com[k][1:]))) < 0.5
            assert abs(g["gap_ms"] - max(summ["worst_gap"][k]["gap_ms"] for k in steady)) < 0.01
            assert g["rows"][-1]["req"] == g["req"] and g["rows"][-1]["commit"]


def test_tables_from_the_raw_files(tmp_path, monkeypatch):
    out = tmp_path / "tables.md"
    monkeypatch.setattr("sys.argv", ["tables.py", "--main", str(V1 / "practice.json"), "--out", str(out)])
    tables.main()
    text = out.read_text()
    assert "| 2.31x | 20.00 |" in text and "| 2.26x | 20.00 |" in text  # the ratios of the first version
    lines = [l for l in text.splitlines() if l.startswith("|")]
    assert len(lines) > 40 and not any("None" in l for l in lines)
    assert "`partb/traces_kaggle.json` | 7e49886 | `mixed` | 34 | 10 |" in text
