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

Batched decode, mixed batches (engine/batch.py) and draft tokens (engine/draft.py) are switches that are off
in the submitted setting. Their forwards have another shape than the oracle's, so the KV they write has other
bits. r.clean counts the positions of a request's KV that still have the oracle's bits. A request with more
KV than that is tainted and its blocks never go into the prefix cache

The guard (engine/guard.py) checks every token of a tainted request. If the best two logits are too close it
does not commit the token. The KV is cut back to the clean part and the request runs again from there with
the oracle's own forwards until it has the token. Such a replay gives no tokens on the way

Twins (switch twins): a request whose prompt equals an earlier one follows that request and gets its tokens
without any forward, at most 8 per step

Why one forward per step: the engine recieves arrivals only between steps, so a longer step delays
them and that delay counts in TTFT. The practice driver costs 0.0026 ms per step and 0.00085 ms
per commit on the kaggle T4 (results/costs/kaggle_costs.json), so more forwards per step would save
almost nothing. What our own step costs outside the forward is in the trace summary (outside_ms)
"""
import time
from collections import Counter, deque

import torch

from engine.kvcache import kv_mib
from engine.trace import Trace
from reference.oracle import CHUNK

MAX_COMMITS = 8  # per request and step, a rule of the brief


class Req:
    def __init__(self, a, ex):
        self.rid = a["request_id"]
        self.arrival_ms = a["arrival_ms"]  # scheduled time given by the driver
        self.prompt = a["prompt_ids"]  # the python list, for the prefix keys
        self.ids = torch.tensor(a["prompt_ids"], dtype=torch.long).to(ex.device, non_blocking=True)  # no wait for the gpu
        self.n_prompt = len(a["prompt_ids"])
        self.n_out = a["output_tokens"]
        self.cache = ex.new_cache()
        self.done = 0     # prompt tokens already prefilled
        self.out = []     #committed tokens
        self.fed = 0      # how many of them were fed back, the next decode feeds out[fed]
        self.ahead = 0    #tokens that are launched but not committed yet (engine/pipeline.py)
        self.last = None  # engine time of the last commit
        self.clean = 0    # positions of the KV with the oracle's bits, always the first ones
        self.replay = False  # the guard cut its KV back, it runs again until it has its next token
        self.lead = None  #the twin whose tokens it gets
        self.twin = None  # its whole prompt as a key, only with the twins switch
        self.draft = None  # KV of the draft model for this request
        self.keys = []    # prefix cache keys of the full blocks, made when first needed

    def in_prefill(self):
        return self.done < self.n_prompt and self.lead is None

    def in_decode(self):
        return self.done == self.n_prompt and len(self.out) + self.ahead < self.n_out and self.lead is None

    def finished(self):
        return len(self.out) >= self.n_out


    def kv(self):
        # tokens in the cache: the prefilled prompt plus every token fed back by a decode
        return self.done + self.fed

    def tainted(self):
        return self.clean < self.kv()

    def key(self, j):
        # prefix cache key of block j: the key of block j - 1 and the tokens of block j
        while len(self.keys) <= j:
            i = len(self.keys)
            parent = self.keys[-1] if self.keys else None
            self.keys.append((parent, tuple(self.prompt[i * CHUNK:(i + 1) * CHUNK])))
        return self.keys[j]



class Engine:
    def __init__(self, ex, policy, eos_id=None, max_active=8, clock=time.monotonic, prefix=None,
                 chunk_graphs=False, batched=False, mixed=0, guard=None, drafts=None, twins=False):
        self.ex = ex
        self.policy = policy
        self.prefix = prefix  # a PrefixCache or None
        self.chunk_graphs = chunk_graphs  # "full" or "all" chunks through the graphs, the bits are the same
        self.batched, self.mixed = batched, mixed  # class G, off in the submitted setting. mixed: tokens per mixed chunk
        self.guard = guard    # a Guard or None. without one a class G token is committed as it is
        self.drafts = drafts  #a PromptLookup, a ModelDraft or None
        self.twins = Twins() if twins else None
        self.given = Counter()  # tokens per request in this step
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
        if r.clean == r.done - got:
            r.clean = r.done
        tok = None
        if not r.in_prefill() and not r.out:  # (a replay can have its tokens already)
            tok = self.first(row)  #the whole prompt was stored, its first token too
            r.replay = False
            self.give(r, tok, emit)
        end = self.clock()
        if tok is not None:
            r.last = end
            self.trace.counts["full_hits"] += 1
        self.trace.counts["prefix_hit_tokens"] += got
        self.finish(r, end)
        self.trace.forward(t_in, start, end, self.clock(), "hit", r.rid, got, r.kv(), "prefix",
                           len(self.queue), len(self.active), tok is not None)

    def first(self, row):
        return torch.argmax(row).item()

    def give(self, r, tok, emit):
        r.out.append(tok)
        self.given[r.rid] += 1
        emit(r.rid, tok)  # at once, a ready token is never held back

    def finish(self, r, t):
        if r.finished():
            self.active.remove(r)
            self.trace.release(r.rid, t, kv_mib(r.cache))
            if self.twins:
                self.twins.keep(r)  #a later twin may need more tokens than this request had
            r.cache = r.draft = None  # its KV goes back to the allocator


    def begin(self, arrivals, emit, t_in):
        # everything before the forward
        self.given.clear()
        self.queue.extend(arrivals)
        self.admit(t_in)
        if self.twins:
            self.twins.serve(self, emit)
        if self.prefix is not None:
            for r in [r for r in self.active if r.in_prefill()]:
                self.reuse(r, emit, t_in)

    def step(self, arrivals, emit):
        t_in = self.clock()
        self.begin(arrivals, emit, t_in)
        got = self.policy.pick(self, t_in)
        if got is None:
            return  # no active request, nothing to run
        r, reason = got
        n_queue, n_active = len(self.queue), len(self.active)

        start = self.clock()
        s = r.done
        others, row = [], None
        ids = self.drafts.propose(r, self) if self.drafts and r.in_decode() and not r.replay else []
        if not ids:
            others = self.riders(r)
        if ids:
            kind, new, toks = self.verify(r, ids)
        elif others:
            kind, new, toks = self.shared(r, others)
        else:
            clean = not r.tainted()
            if r.in_prefill():
                ids = r.ids[s:s + CHUNK]
                graph = self.chunk_graphs == "all" or self.chunk_graphs and len(ids) == CHUNK
                row = self.ex.prefill_graph(r.cache, ids) if graph else self.ex.prefill(r.cache, ids)
                r.done = min(s + CHUNK, r.n_prompt)
                kind, new = "prefill", r.done - s
            else:
                row = self.ex.decode(r.cache, r.out[r.fed])
                r.fed += 1
                kind, new = "decode", 1
            if clean:
                r.clean = r.kv()
            toks = [self.pick_token(r, row)]
        end = self.clock()


        for x, new_toks in zip([r, *others], toks):
            for tok in new_toks:
                self.give(x, tok, emit)
                x.last = end
        if self.prefix is not None and kind == "prefill" and new == CHUNK and not r.tainted():
            j = s // CHUNK  #a full block, keep it for later prompts (after the emit, so no token waits)
            self.prefix.put(r.key(j), self.ex.block(r.cache, j), row.clone())
        for x, new_toks in zip([r, *others], toks):
            if new_toks:
                self.finish(x, end)
        if self.twins:
            self.twins.serve(self, emit)
        out = self.clock()
        self.trace.forward(t_in, start, end, out, kind, r.rid, new, r.kv(), reason, n_queue, n_active, len(toks[0]))
        for x, new_toks in zip(others, toks[1:]):
            self.trace.forward(t_in, start, end, out, "with", x.rid, 1, x.kv(), reason, n_queue, n_active, len(new_toks))


    def pick_token(self, r, row):
        # the tokens a forward of one row gives: none or one
        if r.in_prefill():
            return []
        if self.guard and r.tainted():
            return self.guard.keep(self, r, row[None], [None])
        tok = torch.argmax(row).item()  #ties go to the lowest id, like the oracle's pick
        if r.fed < len(r.out):  # a replay on its way, this token is committed already
            if self.guard:
                self.guard.check(self, r, tok)
            return []
        r.replay = False
        return [tok]


    # forwards with another shape than the oracle's, only with the batched, mixed or draft switches
    def riders(self, r):
        # the other streams that get a token from r's forward. a replay needs the oracle's shape, so it runs alone
        if r.replay or not (self.mixed if r.in_prefill() else self.batched):
            return []
        return sorted((x for x in self.active if x is not r and x.in_decode() and not x.replay), key=lambda x: x.last)

    def shared(self, r, others):
        # one forward for several requests (engine/batch.py)
        caches, last = [x.cache for x in others], [x.out[-1] for x in others]
        s = r.done
        if r.in_prefill():
            rows = self.ex.mixed(r.cache, r.ids[s:s + self.mixed], caches, last)
            r.done = min(s + self.mixed, r.n_prompt)
            kind, new = "mixed", r.done - s
        else:
            rows = self.ex.decode_batch([r.cache, *caches], [r.out[-1], *last])
            r.fed += 1
            kind, new = "decode", 1
        for x in others:
            x.fed += 1
        if self.guard:
            toks = self.guard.keep_all(self, [r, *others], rows)
        else:
            toks = [[tok] for tok in torch.argmax(rows, dim=-1).tolist()]
        if r.in_prefill():
            toks[0] = []
        return kind, new, toks

    def verify(self, r, ids):
        # the last token and the draft tokens in one forward. row i is the model's answer to token i, so a draft
        # token counts as long as it is the answer to the one before it. the row after the last good one gives one more
        n = len(ids)
        rows = self.ex.verify(r.cache, [r.out[-1], *ids])
        r.fed += n + 1
        if self.guard:
            toks = self.guard.keep(self, r, rows, [*ids, None])
        else:
            toks = []
            for tok, guess in zip(torch.argmax(rows, dim=-1).tolist(), [*ids, None]):
                toks.append(tok)
                if tok != guess:
                    break
        if not r.replay:  # (the guard already cut the KV)
            r.fed = len(r.out) + len(toks) - 1
            self.ex.cut(r.cache, r.kv())  #the KV of the wrong draft tokens goes
        good = sum(a == b for a, b in zip(toks, ids))
        self.drafts.learn(r, n, good)
        self.trace.counts["drafted"] += n
        self.trace.counts["accepted"] += good
        return "verify", n + 1, [toks]


class Twins:
    """Requests with equal prompts share their output (class E: the oracle sees only the prompt, so it gives both the same tokens)

    The first request with a prompt leads. A later one with the same prompt copies the leader's tokens, first
    the ones that are out already and then every new one in the step it is committed. If it needs more tokens
    than the leader had, it takes a copy of the leader's KV and goes on alone, now as the leader
    """

    def __init__(self, cap=24):
        self.lead = {}  # prompt -> the request that leads
        self.old = {}   # prompt -> KV of a finished leader
        self.cap = cap  # how many of those are kept

    def keep(self, r):
        if self.lead.get(r.twin) is r and not r.tainted():
            self.old[r.twin] = r.cache
            while len(self.old) > self.cap:
                self.old.pop(next(iter(self.old)))

    def serve(self, eng, emit):
        for r in list(eng.active):
            if r.twin is None:  #just admitted
                r.twin = tuple(r.prompt)
                a = self.lead.setdefault(r.twin, r)
                r.lead = None if a is r else a
            a, k = r.lead, r.twin
            if a is None:
                continue
            new = a.out[len(r.out):r.n_out][:MAX_COMMITS - eng.given[r.rid]]
            if new:
                t = eng.clock()
                for tok in new:
                    eng.give(r, tok, emit)
                r.last = eng.clock()
                eng.trace.counts["twin_hits"] += len(new)
                eng.trace.forward(t, t, r.last, r.last, "twin", r.rid, len(new), 0, "twin", len(eng.queue), len(eng.active), len(new))
            if r.finished():
                r.lead = None
                eng.active.remove(r)
                eng.trace.release(r.rid, r.last, 0.0)
            elif a.finished() and len(r.out) == len(a.out):
                r.lead = None
                if k in self.old:
                    r.cache = eng.ex.copy(self.old[k])
                    r.done, r.fed = r.n_prompt, len(r.out) - 1
                    r.clean = r.kv()
                self.lead[k] = r
