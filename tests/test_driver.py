# driver, metrics, validator and results writer on cpu: fake clock, fake engines and the tiny qwen2
import pytest
from pytest import approx
from tiny_model import tiny_qwen2

from bench.driver import WARMUP, RuleError, run_replay, warmup
from bench.metrics import exact_fraction, latency_points, p95, summary, table, trial_metrics, worst_gaps
from bench.run_practice import run_all, to_trial
from bench.validate import check_trial, validate
from reference.baseline import BaselineEngine
from reference.oracle import oracle_tokens


class FakeClock:
    def __init__(self):
        self.t = 0.0  # seconds

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.sleep_calls = getattr(self, "sleep_calls", 0) + 1
        self.t += s


class Echo:
    """admits FIFO up to 8, each step takes dt ms and gives one token (7) to every active request"""

    def __init__(self, clock=None, dt=10.0):
        self.clock, self.dt = clock, dt
        self.queue, self.active, self.calls = [], [], []

    def step(self, arrivals, emit):
        self.calls.append([dict(a) for a in arrivals])
        self.queue += [dict(a, left=a["output_tokens"]) for a in arrivals]
        while self.queue and len(self.active) < 8:
            self.active.append(self.queue.pop(0))
        if self.clock:
            self.clock.t += self.dt / 1000
        for r in self.active:
            emit(r["request_id"], 7)
            r["left"] -= 1
        self.active = [r for r in self.active if r["left"] > 0]


def req(rid, t, n_out=2, n_prompt=3, steady=False):
    return {"request_id": rid, "arrival_ms": t, "prompt_ids": [1] * n_prompt, "output_tokens": n_out,
            "steady": steady}


def replay(eng, reqs, pressure=False, **kw):
    c = eng.clock
    return run_replay(eng, reqs, pressure, clock=c, sleep=c.sleep, **kw)



def test_arrival_order_and_fields():
    c = FakeClock()
    eng = Echo(c, dt=10)
    # x is later in the fixture but due earlier, r1 and r2 tie on time so fixture order wins
    reqs = [req("r0", 80), req("r1", 0), req("r2", 0), req("y", 5), req("x", 3), req("r3", 80)]
    res = replay(eng, reqs)
    got = [[a["request_id"] for a in call] for call in eng.calls if call]
    assert got == [["r1", "r2"], ["x", "y"], ["r0", "r3"]]
    for call in eng.calls:
        for a in call:
            assert set(a) == {"request_id", "arrival_ms", "prompt_ids", "output_tokens"}  #no steady field
            assert a["arrival_ms"] == res["sched"][a["request_id"]]
    assert res["delivered"]["x"] == approx(10.0)  # first step ran 0..10 ms, so x (due at 3) comes with the next step
    assert all(res["delivered"][k] >= res["sched"][k] for k in res["delivered"])


def test_idle_sleep_until_next_release():
    c = FakeClock()
    eng = Echo(c, dt=10)
    res = replay(eng, [req("a", 0, n_out=2), req("b", 500, n_out=1)])
    assert len(eng.calls) == 3  # no empty steps while nothing is admitted
    assert res["delivered"]["b"] == approx(500.0)
    assert res["commits"]["a"] == approx([10.0, 20.0]) and res["commits"]["b"] == approx([510.0])


def test_pressure_trigger():
    c = FakeClock()
    eng = Echo(c, dt=10)
    steady = [req(f"s{i}", 0, n_out=12, steady=True) for i in range(4)]
    longs = [req("p0", 0, n_out=3, n_prompt=50), req("p1", 25, n_out=3, n_prompt=50)]
    res = replay(eng, steady + longs, pressure=True)
    # 4th token of s0 at 40 ms. p0 is due at 40 and comes with the step that starts at 40
    assert res["trigger_ms"] == approx(40.0)
    assert res["sched"]["p0"] == res["trigger_ms"] and res["sched"]["p1"] == res["trigger_ms"] + 25.0
    assert res["delivered"]["p0"] == res["trigger_ms"] and res["delivered"]["p1"] == approx(70.0)
    assert all(len(res["tokens"][k]) == 12 for k in ("s0", "s1", "s2", "s3"))


def test_pressure_holds_back_until_trigger():
    c = FakeClock()
    eng = Echo(c, dt=10)
    steady = [req(f"s{i}", 0, n_out=12, steady=True) for i in range(4)]
    res = replay(eng, steady + [req("p0", 0, n_out=1)], pressure=True)
    assert [a["request_id"] for a in eng.calls[0]] == ["s0", "s1", "s2", "s3"]  # p0 offset 0 but held back
    assert res["delivered"]["p0"] == res["trigger_ms"] == approx(40.0)


def test_stop_after_last_step():
    c = FakeClock()
    eng = Echo(c, dt=10)
    res = replay(eng, [req("a", 0, n_out=3)])
    assert len(eng.calls) == 3 and len(res["steps"]) == 3
    assert res["steps"][0] == approx([0.0, 10.0, 1, 1])


class Bad(Echo):
    def __init__(self, clock, mode):
        super().__init__(clock)
        self.mode = mode

    def step(self, arrivals, emit):
        self.clock.t += 0.01
        self.stash = emit
        if self.mode == "nine":
            for _ in range(9):
                emit(arrivals[0]["request_id"], 1)
        elif self.mode == "early":
            emit("b", 1)  # b is not delivered yet
        elif self.mode == "unknown":
            emit("zz", 1)
        elif self.mode == "float":
            emit(arrivals[0]["request_id"], 1.0)
        elif self.mode == "extra":
            for _ in range(3):
                emit(arrivals[0]["request_id"], 1)
        elif self.mode == "vocab":
            emit(arrivals[0]["request_id"], 300)
        elif self.mode == "slow":
            self.clock.t += 1.0  # never emits, one second per step
        elif self.mode == "active":
            self.active = list(range(9))


@pytest.mark.parametrize("mode", ["nine", "early", "unknown", "float", "extra", "vocab", "slow", "active"])
def test_rule_checks(mode):
    c = FakeClock()
    eng = Bad(c, mode)
    with pytest.raises(RuleError):
        replay(eng, [req("a", 0, n_out=20 if mode == "nine" else 2), req("b", 50)], vocab=256)


def test_emit_outside_step():
    c = FakeClock()
    eng = Echo(c)
    stash = []
    old = eng.step
    eng.step = lambda arr, emit: (stash.append(emit), old(arr, emit))
    replay(eng, [req("a", 0, n_out=1), req("b", 0, n_out=2)])
    with pytest.raises(RuleError):
        stash[0]("b", 7)


def test_more_than_eight_streaming():
    class NoLimit:  # admits everything and has no .active list, the streaming count must catch it
        def __init__(self, clock):
            self.clock, self.reqs = clock, []

        def step(self, arrivals, emit):
            self.reqs += [dict(a, left=a["output_tokens"]) for a in arrivals]
            self.clock.t += 0.01
            for r in self.reqs:
                if r["left"] > 0:
                    emit(r["request_id"], 7)
                    r["left"] -= 1

    c = FakeClock()
    with pytest.raises(RuleError, match="active"):
        replay(NoLimit(c), [req(f"r{i}", 0, n_out=5) for i in range(9)])



def test_metrics_small():
    assert p95(list(range(1, 13))) == 12   # burst: 12 requests, 12th value
    assert p95([5, 1, 3, 2]) == 5          # pressure: 4 streams, 4th value
    assert p95(list(range(1, 21))) == 19
    assert p95(list(range(1, 101))) == 95
    trial = {"peak_allocated_mib": 10.0,
             "scheduled_arrival_ms": {"a": 0.0, "b": 50.0},
             "commit_ms": {"a": [5.0, 10.0, 40.0], "b": [60.0, 61.0]},
             "token_ids": {"a": [1, 2, 3], "b": [4, 5]}}
    m = trial_metrics(trial, ["a", "b"])
    assert m["ttft_p95"] == 10.0 and m["makespan"] == 61.0 and m["gap_p95"] == 30.0
    assert worst_gaps(trial, ["a"]) == {"a": 30.0}
    assert exact_fraction(trial, {"a": [1, 2, 3], "b": [4, 6]}) == 0.5
    assert latency_points(100, 50) == 20 and latency_points(100, 100) == 10 and latency_points(100, 200) == 5



def small_data(vocab=256):
    import random
    rng = random.Random(3)
    ids = lambda n: [rng.randrange(vocab) for _ in range(n)]
    burst = [dict(request_id=f"b{i}", arrival_ms=t, prompt_ids=ids(n), output_tokens=o, steady=False)
             for i, (t, n, o) in enumerate([(0, 5, 3), (0, 130, 4), (20, 40, 2), (20, 1, 1)])]
    pressure = [dict(request_id=f"s{i}", arrival_ms=0, prompt_ids=ids(10), output_tokens=12, steady=True)
                for i in range(4)]
    pressure += [dict(request_id=f"p{i}", arrival_ms=t, prompt_ids=ids(200), output_tokens=3, steady=False)
                 for i, t in enumerate([0, 10])]
    return {"burst": burst, "pressure": pressure}


@pytest.fixture(scope="module")
def model():
    return tiny_qwen2()


def test_warmup_and_baseline_replay_real_clock(model):
    warmup(lambda: BaselineEngine(model, "cpu"), vocab=256)
    data = small_data()
    want = oracle_tokens(model, data["burst"] + data["pressure"], "cpu")
    for w in ("burst", "pressure"):
        res = run_replay(BaselineEngine(model, "cpu"), data[w], w == "pressure", vocab=256)
        assert res["tokens"] == {r["request_id"]: want[r["request_id"]] for r in data[w]}
        trial = to_trial(res, 0.0)
        assert check_trial(trial, data[w], w == "pressure", want) == []
    assert WARMUP[1]["prompt_ids"] == [21] * 160


def test_run_all_writes_valid_results(model):
    data = small_data()
    oracle = oracle_tokens(model, data["burst"] + data["pressure"], "cpu")
    results, meta = run_all({"baseline": lambda: BaselineEngine(model, "cpu")}, data, rounds=2, vocab=256,
                            log=lambda s: None)
    rec = {"environment": {"gpu": "cpu test", "torch": "x", "transformers": "y",
                           "target_revision": "8faed761d45a263340a0528343f099c05c9a4323"},
           "workloads": results}
    assert validate(rec, data, oracle, ["baseline"], 2) == []
    s = summary(rec, data, oracle)
    assert s["burst"]["baseline"]["exact"] == 1.0 and "gap_p95" in s["pressure"]["baseline"]
    assert "baseline" in table(s)
    assert len(meta) == 4 and meta[1]["trigger_ms"] is not None

    # the validator must catch broken files
    bad = results["burst"]["baseline"]["trials"][0]
    bad["token_ids"]["b0"] = bad["token_ids"]["b0"][:-1]
    assert any("tokens, expected" in x for x in validate(rec, data, oracle, ["baseline"], 2))
    bad["token_ids"]["b0"] = list(oracle["b0"])
    bad["token_ids"]["b1"][0] += 1
    assert any("differs from the oracle at position 0" in x for x in validate(rec, data, oracle, ["baseline"], 2))
    bad["token_ids"]["b1"][0] -= 1
    pt = results["pressure"]["baseline"]["trials"][1]
    pt["scheduled_arrival_ms"]["p1"] += 1.0
    assert any("p1: scheduled" in x for x in validate(rec, data, oracle, ["baseline"], 2))
    pt["scheduled_arrival_ms"]["p1"] -= 1.0
    pt["commit_ms"]["p0"][0] = pt["scheduled_arrival_ms"]["p0"] - 1.0
    assert any("before its arrival" in x for x in validate(rec, data, oracle, ["baseline"], 2))
    assert any("expected a list of 3 trials" in x for x in validate(rec, data, oracle, ["baseline"], 3))
    assert any("optimized" in x for x in validate(rec, data, oracle, ["baseline", "optimized"], 2))


def test_rotating_order():
    data = {"burst": [req("a", 0, n_out=2)],
            "pressure": [req(f"s{i}", 0, n_out=5, steady=True) for i in range(4)] + [req("p", 0, n_out=1)]}
    f = {v: (lambda: Echo()) for v in ("baseline", "optimized", "ablation")}
    results, meta = run_all(f, data, rounds=3, log=lambda s: None)
    order = [m["variant"] for m in meta if m["workload"] == "burst"]
    assert order == ["baseline", "optimized", "ablation", "optimized", "ablation", "baseline",
                     "ablation", "baseline", "optimized"]
    assert all(len(results[w][v]["trials"]) == 3 for w in results for v in results[w])
