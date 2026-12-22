"""Reference engine from the brief, written as literally as we can

- admit FIFO while fewer than max_active requests are active
- each step: one decode forward for every request that was already decoding
  (in admission order), then one 128-token prefill chunk for the oldest
  request that is still in prefill
- one request per forward. The first token comes from the final chunk and
  is fed into that request's next decode

It uses the same forward calls as the oracle, so its tokens should match the
oracle bit for bit
"""
from collections import deque

import torch

from reference.oracle import CHUNK, decode_one, new_cache, pick, prefill_chunk


class Req:
    def __init__(self, r, model, device):
        self.rid = r["request_id"]
        self.ids = torch.tensor(r["prompt_ids"], dtype=torch.long, device=device)
        self.n_prompt = len(r["prompt_ids"])
        self.n_out = r["output_tokens"]
        self.cache = new_cache(model)
        self.done = 0    # prompt tokens already prefilled
        self.out = []    # committed tokens

    def in_prefill(self):
        return self.done < self.n_prompt

    def in_decode(self):
        return not self.in_prefill() and len(self.out) < self.n_out


class BaselineEngine:
    def __init__(self, model, device="cuda", max_active=8, last_row_only=False):
        self.model = model
        self.device = device
        self.max_active = max_active
        self.last_row_only = last_row_only
        self.queue = deque()   # arrived, not admitted yet
        self.active = []       # admitted, in admission order
        self.log = []          # (step, kind, request_id, new_tokens) per forward, for tests


        self.n_step = 0

    def step(self, arrivals, emit):
        self.queue.extend(arrivals)
        while self.queue and len(self.active) < self.max_active:
            self.active.append(Req(self.queue.popleft(), self.model, self.device))

        # 1) one token for each request that was decoding before this step
        for r in [r for r in self.active if r.in_decode()]:
            tok = pick(decode_one(self.model, r.cache, r.out[-1], self.device))
            r.out.append(tok)
            emit(r.rid, tok)
            self.log.append((self.n_step, "decode", r.rid, 1))

        # 2) one chunk for the oldest request still in prefill
        for r in self.active:
            if not r.in_prefill():
                continue
            s = r.done
            row = prefill_chunk(self.model, r.cache, r.ids[s:s + CHUNK], self.last_row_only)
            r.done = min(s + CHUNK, r.n_prompt)
            self.log.append((self.n_step, "prefill", r.rid, r.done - s))
            if not r.in_prefill():  #final chunk, commit the first token
                tok = pick(row)
                r.out.append(tok)
                emit(r.rid, tok)
            break

        self.active = [r for r in self.active if len(r.out) < r.n_out]  # free finished slots
        self.n_step += 1
