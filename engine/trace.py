"""Trace log of one replay: one row per forward, admissions, releases and counters

Nothing is written while the replay runs. Rows go into a list and records() turns them into JSON
lines after the replay, so inside the timed part the log costs only a few list appends

times are host times from the engine clock. A forward that commits a token ends after .item(), which
waits for the gpu, so its end is real. A prefill chunk that is not the last one of its prompt has no
sync: its end is when the cpu finished queueing it and the gpu may still work on it while the next
forward starts

Row fields:
- step_in, step_out: when step() began and returned
- start, end: the forward itself, end includes argmax and .item()
- kind, req, new: prefill or decode, request id, new tokens in this forward. kind hit is not a
  forward: blocks copied from the prefix cache, new is the tokens copied
  kind mixed is a prefill chunk that also carried decode rows. In a forward for several requests the
  other requests get a row of kind with: same times, their own token, not counted as a forward
  kind verify is a decode that also checked draft tokens, new counts all tokens it was fed with. kind twin is
  no forward either: tokens copied from a request with the same prompt
- kv: tokens in that request's cache after the forward
- reason: the policy's reason code (round, ttft, gap, slot, mixed or replay)
- queue, active: queue length and active count when the forward was picked
- commit: how many tokens it gave, all of them were emitted at once
"""
from collections import Counter

KEYS = ("step_in", "start", "end", "step_out", "kind", "req", "new", "kv", "reason", "queue", "active", "commit")
TIMES = ("step_in", "start", "end", "step_out")


def q(xs, p):
    xs = sorted(xs)
    return xs[int(p * (len(xs) - 1))] if xs else None


class Trace:
    def __init__(self):
        self.rows = []   # one tuple per forward, in KEYS order
        self.reqs = {}   # request id -> admitted, released, kv_mib
        self.events = []  #what the guard did
        self.counts = Counter()  # prefix_hit_tokens and full_hits come from the prefix cache, the others from the switches

    def forward(self, *row):
        self.rows.append(row)

    def admit(self, rid, t, queue_left):
        self.reqs[rid] = {"admitted": t, "queue_left": queue_left}
        self.counts["admissions"] += 1

    def release(self, rid, t, mib):
        self.reqs[rid].update(released=t, kv_mib=mib)
        self.counts["releases"] += 1


    def summary(self):
        rows = [dict(zip(KEYS, x)) for x in self.rows]
        fw = [x for x in rows if x["kind"] not in ("hit", "with", "twin")]  #real forwards only
        ms = lambda a, b: (b - a) * 1000
        out = {"forwards": dict(Counter(x["kind"] for x in fw)),
               "reasons": dict(Counter(x["reason"] for x in fw)),
               "hits": sum(x["kind"] == "hit" for x in rows)}
        for k in ("admissions", "releases", "prefix_hit_tokens", "full_hits", "twin_hits"):
            out[k] = self.counts[k]
        for k in ("guard_events", "replay_forwards", "guard_checked", "guard_slips", "drafted", "accepted"):
            if k in self.counts:
                out[k] = self.counts[k]
        out["gap_decisions"] = out["reasons"].get("gap", 0)
        out["slot_decisions"] = out["reasons"].get("slot", 0)


        # time spent in step() outside the forward: admission, policy, emit, release and this log
        outside = [ms(x["step_in"], x["step_out"]) - ms(x["start"], x["end"]) for x in fw]
        dec = [ms(x["start"], x["end"]) for x in fw if x["kind"] == "decode"]
        for name, xs in (("outside_ms", outside), ("decode_ms", dec)):
            if xs:
                out[name] = {"p50": round(q(xs, 0.5), 4), "p95": round(q(xs, 0.95), 4), "max": round(max(xs), 4)}

        # worst gap of every stream and the longest forward inside that gap
        last, n_tok, worst = {}, Counter(), {}
        for i, x in enumerate(rows):
            if not x["commit"]:
                continue
            k = x["req"]
            n_tok[k] += int(x["commit"])
            if k in last:
                j = last[k]
                gap = ms(rows[j]["end"], x["end"])
                if k not in worst or gap > worst[k]["gap_ms"]:
                    inside = range(j + 1, i + 1)
                    m = max(inside, key=lambda n: rows[n]["end"] - rows[n]["start"])
                    worst[k] = {"gap_ms": round(gap, 3), "token": n_tok[k] - int(x["commit"]), "forwards": len(inside),
                                "longest": {"row": m, "kind": rows[m]["kind"], "req": rows[m]["req"],
                                            "new": rows[m]["new"], "ms": round(ms(rows[m]["start"], rows[m]["end"]), 3)}}
            last[k] = i
        out["worst_gap"] = worst
        return out


    def records(self, t0, **tags):
        # json lines for one replay, times in ms since the replay started (t0 from the driver)
        ms = lambda t: round((t - t0) * 1000, 3)
        out = []
        for i, x in enumerate(self.rows):
            d = dict(tags, type="forward", row=i, **dict(zip(KEYS, x)))
            for k in TIMES:
                d[k] = ms(d[k])
            out.append(d)
        for rid, r in self.reqs.items():
            d = dict(tags, type="request", req=rid, **r)
            for k in ("admitted", "released"):
                if k in d:
                    d[k] = ms(d[k])
            if "kv_mib" in d:
                d["kv_mib"] = round(d["kv_mib"], 4)
            out.append(d)
        out += [dict(tags, type="guard", **e) for e in self.events]
        out.append(dict(tags, type="summary", **self.summary()))
        return out
