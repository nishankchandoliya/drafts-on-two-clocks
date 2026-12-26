"""Scheduling policies: which single-request forward runs next

pick(eng, now) sees the engine (eng.active in admission order, eng.queue) and returns
(request, reason) or None. The kind of forward follows from the request: a prefill chunk while its
prompt is not done, else a decode. Reason codes go into the trace: round, ttft, gap, slot
"""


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
