"""Pipelining: the next forward is launched while the last one still runs (switch pipeline)

With graphs the cpu needs about 12 ms to launch a decode and the gpu 17 to 19 ms to run it. The normal engine
waits for the token (.item()), then it emits it and only then launches the next forward, so the gpu has
nothing to do for a moment after every token. Here one forward is always in flight:

1 pick and launch forward i + 1 while forward i runs
2 wait for forward i, emit its token at once
3 return, the driver can deliver new arrivals

The argmax stays on the gpu. If the same request runs twice in a row its next decode reads the token from there. The
cpu gets a copy in pinned memory and an event tells when it is there, so nothing else waits for the gpu. How many
tokens a request gets is known from the start (EOS does not stop it), so no forward is ever launched for nothing

Every forward keeps the oracle's shape, only the waiting changes (class E). New arrivals and freed slots
are seen one forward later. A chunk that is not in the graphs takes the cpu longer than the running forward needs, so
the engine first waits for that one and emits its token
"""
from types import SimpleNamespace

import torch

from engine.core import Engine
from reference.oracle import CHUNK


class Later:
    # a token that is still being computed. get() waits for it
    def __init__(self, row):
        self.on_gpu = torch.argmax(row)  #its own tensor, the next forward may overwrite the row
        self.host = self.on_gpu.to("cpu", non_blocking=True)  # pinned memory when the row is on a gpu
        self.event = None
        if row.is_cuda:
            self.event = torch.cuda.Event()
            self.event.record()

    def wait(self):
        if self.event is not None:
            self.event.synchronize()

    def get(self):
        self.wait()
        return int(self.host)



class PipeEngine(Engine):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.flying = None  # the forward that was launched last
        self.landed = 0.0   # when the one before it was done

    def first(self, row):
        return row.get()  # the prefix cache stores a Later next to each block here

    def step(self, arrivals, emit):
        t_in = self.clock()
        self.begin(arrivals, emit, t_in)
        got = self.policy.pick(self, t_in)
        if got and self.flying and got[0].in_prefill() and not self.by_graph(got[0]):
            self.land(emit)
        new = self.launch(*got) if got else None
        if self.flying:
            self.land(emit)
        self.flying = new


    def by_graph(self, r):
        n = min(CHUNK, r.n_prompt - r.done)
        return self.ex.has_graph(n) if self.chunk_graphs == "all" else self.chunk_graphs and n == CHUNK


    def launch(self, r, reason):
        f = SimpleNamespace(r=r, reason=reason, start=self.clock(), queue=len(self.queue), active=len(self.active))
        s = r.done
        if r.in_prefill():
            ids = r.ids[s:s + CHUNK]
            row = self.ex.prefill_graph(r.cache, ids) if self.by_graph(r) else self.ex.prefill(r.cache, ids)
            r.done = min(s + CHUNK, r.n_prompt)
            f.kind, f.new = "prefill", r.done - s
        else:
            # its last token is known, or the forward in flight is making it
            row = self.ex.decode(r.cache, r.out[r.fed] if r.fed < len(r.out) else self.flying.tok.on_gpu)
            r.fed += 1
            f.kind, f.new = "decode", 1
        f.tok = Later(row)
        f.gives = not r.in_prefill() and r.fed == len(r.out) + r.ahead  # else its token is out already (a twin that catches up)
        r.ahead += f.gives
        r.clean = f.kv = r.kv()
        if self.prefix is not None and f.kind == "prefill" and f.new == CHUNK:
            j = s // CHUNK
            self.prefix.put(r.key(j), self.ex.block(r.cache, j), f.tok)
        return f


    def land(self, emit):
        f, self.flying = self.flying, None
        f.tok.wait()
        end, r = self.clock(), f.r
        start = max(f.start, self.landed)  # it could not start before the one ahead of it was done
        self.landed = end
        if f.gives:
            r.ahead -= 1
            self.give(r, f.tok.get(), emit)
            r.last = end
            self.finish(r, end)
        if self.twins:
            self.twins.serve(self, emit)
        self.trace.forward(start, start, end, self.clock(), f.kind, r.rid, f.new, f.kv, f.reason, f.queue, f.active, int(f.gives))
