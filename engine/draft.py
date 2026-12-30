"""Draft tokens: guess the next tokens cheaply and let one forward of the target model check all of them

The engine feeds the last token and k guesses in one forward (verify in engine/core.py). Every guess that is the
model's own answer to the token before it is kept and the first row after that gives one more token, so a
forward gives 1 to k + 1 tokens. The output does not depend on the guesses, only the speed does. But a forward over
k + 1 tokens has another shape than k + 1 decodes (class G, audit T9), so it needs the guard

PromptLookup: no model. It looks for the last 3, 2 or 1 tokens earlier in the prompt and the output and proposes
what came after them (Saxena 2023). Good on text that repeats itself, useless on random tokens

ModelDraft: Qwen2.5-0.5B with its own KV and its own decode graphs. Its bits don't matter, a wrong guess only costs
time. It needs its own prefill of the prompt, that happens when it drafts for a request the first time

How many: the verify forward runs as graphs and costs about the same as a decode, so the lookup does not look at the
load. The model's guesses cost a forward each that all other streams wait for, so k shrinks with the number
of streams (k / streams) and is 0 when there are more than k. Both get careful when guesses are wrong (r.miss)
"""
from types import SimpleNamespace

import torch


K_MAX = 7  # 8 commits per request and step are allowed, the last one comes for free
DRAFT, DRAFT_REVISION = "Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987"


def load_draft(target, device):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(DRAFT, revision=DRAFT_REVISION, dtype=target.dtype)
    if m.config.vocab_size != target.config.vocab_size:
        raise ValueError("the draft model has another vocabulary")
    return m.to(device).eval()



def room(r, eng, k):
    # guesses that still make sense: not past the end of the output and not over the 8 commits
    return min(k, r.n_out - len(r.out) - 1, K_MAX - eng.given[r.rid])


class PromptLookup:
    sizes = (3, 2, 1)

    def __init__(self, k=K_MAX):
        self.k = k

    def index(self, r):
        # n-gram -> where the text went on after its latest occurence. grows with the output
        d = r.draft
        if d is None:
            d = r.draft = SimpleNamespace(seq=list(r.prompt), grams={}, seen=0, miss=0)
        d.seq += r.out[len(d.seq) - r.n_prompt:]
        for i in range(d.seen, len(d.seq) - 1):  #the last token has nothing after it yet
            for n in self.sizes:
                if i + 1 >= n:
                    d.grams[tuple(d.seq[i + 1 - n:i + 1])] = i + 1
        d.seen = max(d.seen, len(d.seq) - 1)
        return d


    def propose(self, r, eng):
        k = room(r, eng, self.k)
        if k < 1:
            return []
        d = self.index(r)
        for n in self.sizes:
            if n <= min(d.miss, 2):  # after wrong guesses only a longer match counts
                break
            at = d.grams.get(tuple(d.seq[-n:]))
            if at is not None:
                out = []
                for i in range(at, at + k):  # past the end it goes on with its own guesses, a loop repeats like that
                    out.append(d.seq[i] if i < len(d.seq) else out[i - len(d.seq)])
                return out
        return []

    def learn(self, r, n, good):
        r.draft.miss = 0 if good else r.draft.miss + 1



class ModelDraft:
    def __init__(self, ex, k=4):
        self.ex = ex  # a GraphExecutor of the draft model
        self.k = k


    @torch.no_grad()
    def propose(self, r, eng):
        streams = sum(x.in_decode() for x in eng.active)
        k = room(r, eng, self.k // max(1, streams))
        d = r.draft
        if k < 1 or (d is not None and d.miss >= 3):
            return []
        if d is None:
            d = r.draft = SimpleNamespace(cache=self.ex.new_cache(), n=0, miss=0)
        todo = [*r.prompt, *r.out][d.n:]  # what the draft model has not seen
        if len(todo) > 3 or d.n == 0:  # a decode needs some KV, so also a prompt of 1 or 2 tokens starts here
            row = self.ex.prefill(d.cache, torch.tensor(todo, device=self.ex.device))  # in one piece, its bits don't matter
        else:
            for t in todo:
                row = self.ex.decode(d.cache, t)
        d.n += len(todo)
        out = [torch.argmax(row)]
        while len(out) < k:
            out.append(torch.argmax(self.ex.decode(d.cache, out[-1])))  # stays on the gpu, no wait per token
            d.n += 1
        return torch.stack(out).tolist()

    def learn(self, r, n, good):
        d = r.draft
        d.miss = 0 if good else d.miss + 1
        d.n = r.n_prompt + len(r.out) + min(good, n - 1)  #the last guess was never fed
        self.ex.cut(d.cache, d.n)
