"""Engine core: request manager and commit path around one executor and one policy

step(arrivals, emit) follows the engine step of the design:
1 the arrivals go to the end of the queue in the order they came
2 FIFO admission while fewer than max_active requests are active. The prompt is copied to the
  device once and the request gets its own empty cache (engine/kvcache.py)
3 the policy picks the next forward: a prefill chunk or a decode for one request, always in the
  oracle's shape (chunks of 128 from position 0, decodes of one token)
4 the executor runs it, chunks through the model forward and decodes through the graphs
5 argmax on the device and .item(). If the forward gave a token it is emitted at once, then the
  request's clock is updated and a finished request frees its slot
6 return

Commit rules: the first token comes from the last chunk of the prompt. Every request gets exactly
output_tokens tokens and EOS is an ordinary token, so output_tokens = 1 finishes right after the
prefill. A forward commits at most one token. A full prefix hit adds its first token in the same
step, so a request gets at most two tokens per step (the brief allows 8)

Prefix cache (when the engine has one, engine/kvcache.py): before the policy picks, every request
still in prefill copies the full blocks it shares with earlier prompts. If that covers its whole
prompt its first token is the argmax of the stored row and goes out at once. After every full chunk
the new block is stored for later requests. A copy is not a forward, the trace logs it as kind hit

Batched decode and mixed batches (engine/batch.py) are two switches that are off in the submitted setting.
With them one forward can serve several requests. Such a request is marked tainted: its KV no longer has
the oracle's bits, so its blocks never go into the prefix cache

Why one forward per step: the engine recieves arrivals only between steps, so a longer step delays
them and that delay counts in TTFT. The practice driver costs 0.0026 ms per step and 0.00085 ms
per commit on the kaggle T4 (results/costs/kaggle_costs.json), so more forwards per step would save
almost nothing. What our own step costs outside the forward is in the trace summary (outside_ms)
"""
import time
from collections import deque

import torch

from engine.kvcache import kv_mib
from engine.trace import Trace
from reference.oracle import CHUNK


class Req:
    def __init__(self, a, ex):
        self.rid = a["request_id"]
        self.arrival_ms = a["arrival_ms"]  # scheduled time given by the driver
        self.prompt = a["prompt_ids"]  # the python list, for the prefix keys
        self.ids = torch.tensor(a["prompt_ids"], dtype=torch.long, device=ex.device)
        self.n_prompt = len(a["prompt_ids"])
        self.n_out = a["output_tokens"]
        self.cache = ex.new_cache()
        self.done = 0     # prompt tokens already prefilled
        self.out = []     #committed tokens
        self.last = None  # engine time of the last commit
        self.tainted = False  # true once a forward of another shape touched its KV (batched or mixed)
        self.keys = []    # prefix cache keys of the full blocks, made when first needed

    def in_prefill(self):
        return self.done < self.n_prompt

    def in_decode(self):
        return not self.in_prefill() and len(self.out) < self.n_out

    def finished(self):
        return len(self.out) >= self.n_out


    def kv(self):
        # tokens in the cache: the prefilled prompt plus every token fed back by a decode
        return self.done + max(0, len(self.out) - 1)

    def key(self, j):
        # prefix cache key of block j: the key of block j - 1 and the tokens of block j
        while len(self.keys) <= j:
            i = len(self.keys)
            parent = self.keys[-1] if self.keys else None
            self.keys.append((parent, tuple(self.prompt[i * CHUNK:(i + 1) * CHUNK])))
        return self.keys[j]



class Engine:
    def __init__(self, ex, policy, eos_id=None, max_active=8, clock=time.monotonic, prefix=None,
                 chunk_graphs=False, batched=False, mixed=0):
        self.ex = ex
        self.policy = policy
        self.prefix = prefix  # a PrefixCache or None
        self.chunk_graphs = chunk_graphs  # full chunks through the graphs, the bits are the same
        self.batched, self.mixed = batched, mixed  # class G, off in the submitted setting. mixed: tokens per mixed chunk
        self.eos_id = eos_id  # kept only for the record, eos does not end a request
        self.max_active = max_active
        self.clock = clock
        self.queue = deque()  # arrived, not admitted yet
        self.active = []      # admitted, in admission order
        self.trace = Trace()

    def admit(self, now):
        while self.queue and len(self.active) < self.max_active:
            r = Req(self.queue.popleft(), self.ex)
            self.active.append(r)
            self.trace.admit(r.rid, now, len(self.queue))


    def reuse(self, r, emit, t_in):
        # copies the stored blocks that come next in r's prompt, see the docstring at the top
        start, got, row = self.clock(), 0, None
        while r.done + CHUNK <= r.n_prompt:  # only full blocks, done is always a multiple of 128 here
            hit = self.prefix.get(r.key(r.done // CHUNK))
            if hit is None:
                break
            kv, row = hit
            self.ex.load(r.cache, kv)
            r.done += CHUNK
            got += CHUNK
        if not got:
            return
        tok = None
        if not r.in_prefill():
            tok = torch.argmax(row).item()  #the whole prompt was stored, its first token too
            r.out.append(tok)
            emit(r.rid, tok)
        end = self.clock()
        if tok is not None:
            r.last = end
            self.trace.counts["full_hits"] += 1
        self.trace.counts["prefix_hit_tokens"] += got
        self.finish(r, end)
        self.trace.forward(t_in, start, end, self.clock(), "hit", r.rid, got, r.kv(), "prefix",
                           len(self.queue), len(self.active), tok is not None)

    def finish(self, r, t):
        if r.finished():
            self.active.remove(r)
            self.trace.release(r.rid, t, kv_mib(r.cache))
            r.cache = None  # its KV goes back to the allocator


    def step(self, arrivals, emit):
        t_in = self.clock()
        self.queue.extend(arrivals)
        self.admit(t_in)
        if self.prefix is not None:
            for r in [r for r in self.active if r.in_prefill()]:
                self.reuse(r, emit, t_in)
        got = self.policy.pick(self, t_in)
        if got is None:
            return  # no active request, nothing to run
        r, reason = got
        n_queue, n_active = len(self.queue), len(self.active)

        start = self.clock()
        s = r.done
        others = self.riders(r)
        if others:
            toks = self.shared(r, others)
            kind, new = ("mixed", r.done - s) if r.done > s else ("decode", 1)
        elif r.in_prefill():
            ids = r.ids[s:s + CHUNK]
            graph = self.chunk_graphs and len(ids) == CHUNK  #a shorter last chunk always goes through the model
            row = self.ex.prefill_graph(r.cache, ids) if graph else self.ex.prefill(r.cache, ids)
            r.done = min(s + CHUNK, r.n_prompt)
            kind, new = "prefill", r.done - s
            toks = [None if r.in_prefill() else torch.argmax(row).item()]  # first token from the last chunk
        else:
            row = self.ex.decode(r.cache, r.out[-1])
            kind, new = "decode", 1
            toks = [torch.argmax(row).item()]  #ties go to the lowest id, like the oracle's pick
        end = self.clock()


        for x, tok in zip([r, *others], toks):
            if tok is not None:
                x.out.append(tok)
                emit(x.rid, tok)  # at once, a ready token is never held back
                x.last = end
        if self.prefix is not None and kind == "prefill" and new == CHUNK and not r.tainted:
            j = s // CHUNK  #a full block, keep it for later prompts (after the emit, so no token waits)
            self.prefix.put(r.key(j), self.ex.block(r.cache, j), row.clone())
        for x in [r, *others]:
            self.finish(x, end)
        out = self.clock()
        self.trace.forward(t_in, start, end, out, kind, r.rid, new, r.kv(), reason, n_queue, n_active, toks[0] is not None)
        for x in others:
            self.trace.forward(t_in, start, end, out, "with", x.rid, 1, x.kv(), reason, n_queue, n_active, True)


    # forwards for several requests at once, only with the batched or mixed switch (engine/batch.py)
    def riders(self, r):
        # the other streams that get a token from r's forward
        if not (self.mixed if r.in_prefill() else self.batched):
            return []
        return sorted((x for x in self.active if x is not r and x.in_decode()), key=lambda x: x.last)

    def shared(self, r, others):
        caches, last = [x.cache for x in others], [x.out[-1] for x in others]
        for x in [r, *others]:
            x.tainted = True
        if not r.in_prefill():
            rows = self.ex.decode_batch([r.cache, *caches], [r.out[-1], *last])
            return torch.argmax(rows, dim=-1).tolist()
        rows = self.ex.mixed(r.cache, r.ids[r.done:r.done + self.mixed], caches, last)
        r.done = min(r.done + self.mixed, r.n_prompt)
        toks = torch.argmax(rows, dim=-1).tolist()
        return [None if r.in_prefill() else toks[0], *toks[1:]]
