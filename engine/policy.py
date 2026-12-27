"""Scheduling policies: which single-request forward runs next

pick(eng, now) sees the engine (eng.active in admission order, eng.queue) and returns
(request, reason) or None. The kind of forward follows from the request: a prefill chunk while its
prompt is not done, else a decode. Reason codes go into the trace: round, ttft, gap, slot (and mixed
with that switch)
"""
import math
import statistics
from collections import deque


class BaselineOrderPolicy:
    """The reference engine's order, handed out one forward at a time

    A round is what the reference engine does in one step: a decode for every request that was
    already decoding when the round started (admission order), then one chunk for the oldest request
    still in prefill. The round is planned when it starts, so a request admitted in the middle of a
    round waits for the next one, just like it waits for the next step in the reference engine
    """
    name = "baseline-order"

    def __init__(self):
        self.plan = []


    def pick(self, eng, now):
        while self.plan:
            r, reason = self.plan.pop(0)
            if not r.finished():  #only a guard, a planned request can not finish before its turn
                return r, reason
        self.plan = [(r, "round") for r in eng.active if r.in_decode()]
        waiting = [r for r in eng.active if r.in_prefill()]
        if waiting:
            self.plan.append((waiting[0], "ttft"))
        return self.plan.pop(0) if self.plan else None



class TwoClockPolicy:
    """Two clocks: keep every stream's gap under G, otherwise serve first tokens

    A stream is a request that is decoding. Its clock is the time since its last commit. Before every
    forward:
    1 gap: work for a first token (a prefill chunk, or a decode that only frees a slot) runs only if
      after it every stream still gets its next token within G of its last one. The check serves the
      streams in the order of their last commit, earliest deadline first (Horn 1974), because with
      the same G for all of them that order is the best one. If one would be late, the stream with
      the oldest commit goes now
    2 ttft: otherwise the next chunk of the oldest request still in prefill (FIFO)
    3 slot: nothing to prefill, all slots full and requests waiting: decode the request nearest to
      finishing, so a slot frees as early as possible
    4 round: else decode the stream with the oldest commit (round robin)

    G = inf is prefill first, G = 0 is decode first. The order of forwards is the only thing this
    changes, every forward keeps the oracle's shape (class E)

    Options, all off in v1.0 (engine/config.py): per_stream_ms adds to G for every running stream, because
    one round over n streams takes longer with every stream. guess = "median" takes the median of the window
    below and not the slowest. One slow chunk can block all later chunks with the slowest: while none runs,
    no new time comes in to replace it. batched means one decode forward serves all streams and
    mixed that a chunk carries their decode rows

    The check needs the time of a chunk and of a decode. Both are read from the engine's own trace:
    the slowest of the last 8 forwards of that kind, so a guess errs on the safe side. The first
    guesses are a little above the kaggle T4 numbers
    """
    name = "two-clock"
    first_guess = {"prefill": 0.050, "decode": 0.025}  # seconds, used untill the trace has a forward of that kind

    def __init__(self, gap_ms=math.inf, slot=True, per_stream_ms=0.0, guess="max", batched=False, mixed=False):
        self.G = gap_ms / 1000  # the engine clock counts seconds
        self.per_stream = per_stream_ms / 1000
        self.slot = slot
        self.guess = guess
        self.batched, self.mixed = batched, mixed
        self.seen = 0
        self.last = {"prefill": deque(maxlen=8), "decode": deque(maxlen=8), "mixed": deque(maxlen=8)}

    def learn(self, eng):
        rows = eng.trace.rows
        for x in rows[self.seen:]:
            if x[4] in self.last:  #x[4] is the kind, x[1] and x[2] start and end
                self.last[x[4]].append(x[2] - x[1])
        self.seen = len(rows)

    def cost(self, kind):
        xs = self.last[kind]
        if not xs:
            return self.first_guess[kind]
        return statistics.median(xs) if self.guess == "median" else max(xs)


    def safe(self, streams, now, work, first=None):
        # true when every stream still meets last + G after `work` seconds of other work
        # first: a stream that the work itself serves (the slot decode), it is not waiting
        t = now + work
        d = self.cost("decode")
        limit = self.G + self.per_stream * len(streams)
        if self.batched:  #one forward serves all of them
            return all(t + d - r.last <= limit for r in streams)
        for r in streams:  # already sorted by last commit
            if r is first:
                continue
            t += d
            if t - r.last > limit:
                return False
        return True

    def pick(self, eng, now):
        self.learn(eng)
        streams = sorted((r for r in eng.active if r.in_decode()), key=lambda r: r.last)
        waiting = [r for r in eng.active if r.in_prefill()]
        if self.mixed and waiting and streams:
            return waiting[0], "mixed"  # the streams get their token in the same forward, nobody waits
        if waiting:
            want, why, work = waiting[0], "ttft", self.cost("prefill")
        elif self.slot and not self.batched and streams and eng.queue and len(eng.active) >= eng.max_active:
            want = min(streams, key=lambda r: (r.n_out - len(r.out), r.last))  #fewest tokens left
            why, work = "slot", self.cost("decode")
        elif streams:
            return streams[0], "round"
        else:
            return None
        if streams and not self.safe(streams, now, work, want if why == "slot" else None):
            return streams[0], "gap"
        return want, why
