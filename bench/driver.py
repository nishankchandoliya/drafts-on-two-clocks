"""Practice driver: replays one trace against an engine the way the brief says

- before each step all due arrivals are passed in, sorted by scheduled time and
  then by fixture order. the steady field is never passed
- pressure: requests that are not steady wait for the trigger, the first time
  any steady stream commits its 4th token. their scheduled time becomes
  trigger + fixture offset
- every commit gets its timestamp inside emit
- if nothing is admitted or queued the driver sleeps until the next release
- it stops after the step that completes every request

The rule checks run on every replay and raise RuleError
"""
import time

LIMIT_MS = 90_000.0  # replay deadline from the brief
MAX_COMMITS = 8      # per request per call to step

# warmup from the brief: two requests at time 0, three tokens each
WARMUP = [
    {"request_id": "warmup-0", "arrival_ms": 0, "prompt_ids": [17] * 32, "output_tokens": 3},
    {"request_id": "warmup-1", "arrival_ms": 0, "prompt_ids": [21] * 160, "output_tokens": 3},
]


class RuleError(Exception):
    pass


def run_replay(engine, reqs, pressure, max_active=8, vocab=None, limit_ms=LIMIT_MS,
               clock=time.monotonic, sleep=time.sleep):
    t0 = clock()
    now = lambda: (clock() - t0) * 1000.0  #ms since replay start

    ids = [r["request_id"] for r in reqs]
    if len(set(ids)) != len(ids):
        raise RuleError("request ids are not unique")
    by_id = {r["request_id"]: r for r in reqs}
    order = {k: i for i, k in enumerate(ids)}
    steady = {k: bool(by_id[k].get("steady", False)) for k in ids}
    need = {k: by_id[k]["output_tokens"] for k in ids}
    # pressure requests that are not steady get their time only when the trigger fires
    sched = {k: float(by_id[k]["arrival_ms"]) if (not pressure or steady[k]) else None for k in ids}
    tokens = {k: [] for k in ids}
    commits = {k: [] for k in ids}
    delivered = {}   # request id -> time it was passed to step
    steps = []       # [start_ms, end_ms, n_arrivals, n_commits] per step
    trig = None
    in_step = False
    got = {}         #commits per request in the current step



    def emit(rid, tok):
        nonlocal trig
        t = now()  # timestamp first, the checks below are not part of it
        if not in_step:
            raise RuleError(f"emit outside step for {rid!r}")
        if rid not in need:
            raise RuleError(f"unknown request id {rid!r}")
        if rid not in delivered:
            raise RuleError(f"{rid}: emit before the request was delivered")
        if type(tok) is not int:
            raise RuleError(f"{rid}: token {tok!r} is {type(tok).__name__}, not a python int")
        if vocab is not None and not 0 <= tok < vocab:
            raise RuleError(f"{rid}: token {tok} outside the vocab")
        if len(tokens[rid]) >= need[rid]:
            raise RuleError(f"{rid}: more than {need[rid]} tokens")
        got[rid] = got.get(rid, 0) + 1
        if got[rid] > MAX_COMMITS:
            raise RuleError(f"{rid}: more than {MAX_COMMITS} commits in one step")
        commits[rid].append(t)
        tokens[rid].append(tok)
        if pressure and trig is None and steady[rid] and len(commits[rid]) == 4:
            trig = t
            for k in ids:
                if not steady[k]:
                    sched[k] = trig + float(by_id[k]["arrival_ms"])

    while any(len(tokens[k]) < need[k] for k in ids):
        t = now()
        if t > limit_ms:
            raise RuleError(f"replay passed {limit_ms / 1000:.0f} s")
        due = [k for k in ids if k not in delivered and sched[k] is not None and sched[k] <= t]
        due.sort(key=lambda k: (sched[k], order[k]))
        busy = any(k in delivered and len(tokens[k]) < need[k] for k in ids)

        if not due and not busy:
            # nothing admitted or queued: sleep untill the next release
            left = [sched[k] for k in ids if k not in delivered and sched[k] is not None]
            if not left:
                raise RuleError("requests left but none can be released (trigger never fired?)")
            nxt = min(left)
            while now() < nxt:
                sleep(max(0.0, nxt - now()) / 1000.0)
            continue

        arrivals = [{"request_id": k, "arrival_ms": sched[k], "prompt_ids": list(by_id[k]["prompt_ids"]),
                     "output_tokens": need[k]} for k in due]
        got = {}
        start = now()
        for k in due:
            delivered[k] = start
        in_step = True
        try:
            engine.step(arrivals, emit)
        finally:
            in_step = False
        steps.append([start, now(), len(arrivals), sum(got.values())])

        # at most max_active admitted. a request that started streaming and is not done must be
        # admitted, so this count is a lower bound. engines with an .active list are checked directly
        streaming = sum(1 for k in delivered if 0 < len(tokens[k]) < need[k])
        active = getattr(engine, "active", None)
        if streaming > max_active or (active is not None and len(active) > max_active):
            raise RuleError(f"more than {max_active} active requests after step {len(steps)}")

    return {"tokens": tokens, "commits": commits, "sched": sched, "delivered": delivered,
            "trigger_ms": trig, "steps": steps, "t0": t0}  # t0 lines up the engine's own trace times



def warmup(factory, **kw):
    # a fresh engine on the two warmup requests. nothing from it is kept
    run_replay(factory(), WARMUP, pressure=False, **kw)
