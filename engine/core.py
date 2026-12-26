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
prefill. A step commits at most one token per request (the brief allows 8)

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
        self.ids = torch.tensor(a["prompt_ids"], dtype=torch.long, device=ex.device)
        self.n_prompt = len(a["prompt_ids"])
        self.n_out = a["output_tokens"]
        self.cache = ex.new_cache()
        self.done = 0     # prompt tokens already prefilled
        self.out = []     #committed tokens
        self.last = None  # engine time of the last commit

    def in_prefill(self):
        return self.done < self.n_prompt

    def in_decode(self):
        return not self.in_prefill() and len(self.out) < self.n_out

    def finished(self):
        return len(self.out) >= self.n_out


    def kv(self):
        # tokens in the cache: the prefilled prompt plus every token fed back by a decode
        return self.done + max(0, len(self.out) - 1)



class Engine:
    def __init__(self, ex, policy, eos_id=None, max_active=8, clock=time.monotonic):
        self.ex = ex
        self.policy = policy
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


    def step(self, arrivals, emit):
        t_in = self.clock()
        self.queue.extend(arrivals)
        self.admit(t_in)
        got = self.policy.pick(self, t_in)
        if got is None:
            return  # no active request, nothing to run
        r, reason = got
        n_queue, n_active = len(self.queue), len(self.active)

        start = self.clock()
        if r.in_prefill():
            s = r.done
            row = self.ex.prefill(r.cache, r.ids[s:s + CHUNK])
            r.done = min(s + CHUNK, r.n_prompt)
            kind, new = "prefill", r.done - s
            tok = None if r.in_prefill() else torch.argmax(row).item()  # first token from the last chunk
        else:
            row = self.ex.decode(r.cache, r.out[-1])
            kind, new = "decode", 1
            tok = torch.argmax(row).item()  #ties go to the lowest id, like the oracle's pick
        end = self.clock()


        if tok is not None:
            r.out.append(tok)
            emit(r.rid, tok)  # at once, a ready token is never held back
            r.last = end
        if r.finished():
            self.active.remove(r)
            self.trace.release(r.rid, end, kv_mib(r.cache))
            r.cache = None  # its KV goes back to the allocator
        self.trace.forward(t_in, start, end, self.clock(), kind, r.rid, new, r.kv(), reason,
                           n_queue, n_active, tok is not None)
