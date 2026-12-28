"""Forwards for several requests at once (class G, off in the submitted setting)

BatchDecode: one decode step for M streams. Part A and part B of every layer see M rows, attention still
runs per stream on its own cache, exactly like the single decode. Every M has its own seperate set of graphs

mixed_step: one prefill chunk and the decode rows of the streams in the same matrix multiplies, eager
because the number of rows changes. Only the rows that pick a token go through lm_head

The audit showed that a row's bits depend on how many rows the matrix multiply has (T6 and T7), so tokens
from here can differ from the oracle. self_test() checks that on the machine we run on
"""
import random

import torch

from engine.executor import Chain, chunk_mask
from engine.lean import append_kv, hf_attention, part_a, part_b

M_MAX = 8


class BatchDecode(Chain):
    def __init__(self, ex, M):
        super().__init__(ex, M, 1)  # M sequences with one new token each
        self.ex = ex

    @torch.no_grad()
    def run(self, caches, tokens):
        for j, (c, t) in enumerate(zip(caches, tokens)):  # row by row, a tensor made from a python list would wait for the gpu
            cos, sin = self.ex.rope(c.get_seq_length())
            self.ids[j].fill_(t)
            self.cos[j].copy_(cos[0])
            self.sin[j].copy_(sin[0])
        self.embed()
        for i, (layer, run_a, (q, k, v), run_b) in enumerate(self.layers):
            run_a()
            for j, c in enumerate(caches):
                keys, values = append_kv(c.layers[i], k[j:j + 1], v[j:j + 1])
                self.att[j:j + 1].copy_(hf_attention(layer.self_attn, q[j:j + 1], keys, values))
            run_b()
        self.head()
        return self.logits[:, -1]  #[M, vocab], a view of the fixed buffer



@torch.no_grad()
def mixed_step(ex, cache, ids, caches, tokens):
    """Runs the chunk `ids` of one request and one decode for every cache in `caches` together.
    Returns the logits rows [1 + n, vocab]: the last row of the chunk, then one per stream"""
    model, m = ex.model, ex.model.model
    c, past = len(ids), cache.get_seq_length()
    rows = torch.cat([ids, *(torch.full((1,), t, dtype=torch.long, device=ex.device) for t in tokens)])[None]
    ropes = [ex.rope(past, c), *(ex.rope(x.get_seq_length()) for x in caches)]
    cos, sin = (torch.cat(x, dim=1) for x in zip(*ropes))
    h = m.embed_tokens(rows)  # one sequence with c + n rows
    mask = chunk_mask(model, cache, h[:, :c])  # the one the model makes for this chunk on its own
    for i, layer in enumerate(m.layers):
        q, k, v = part_a(layer, h, cos, sin)
        att = layer.self_attn
        keys, values = cache.update(k[:, :, :c], v[:, :, :c], i)
        outs = [hf_attention(att, q[:, :, :c], keys, values, mask)]
        for j, x in enumerate(caches):
            r = slice(c + j, c + j + 1)
            keys, values = append_kv(x.layers[i], k[:, :, r], v[:, :, r])
            outs.append(hf_attention(att, q[:, :, r], keys, values))
        h = part_b(layer, h, torch.cat(outs, dim=1))
    return model.lm_head(m.norm(h)[:, c - 1:])[0]


@torch.no_grad()
def self_test(ex, seed=0):
    """True if batched rows have the single decode's bits for every M from 2 to 8 (audit T6 again)"""
    rng = random.Random(seed)
    hi = min(ex.model.config.vocab_size, 151643)
    states = []
    for j in range(M_MAX):  # 8 short prompts of different length
        c = ex.new_cache()
        n = 9 + 13 * j
        row = ex.prefill(c, torch.tensor([rng.randrange(hi) for _ in range(n)], device=ex.device))
        states.append((c, torch.argmax(row).item(), n))

    def back():
        for c, _, n in states:  #drop the token a decode added
            for l in c.layers:
                l.keys, l.values = l.keys[:, :, :n], l.values[:, :, :n]

    single = [ex.decode(c, t).clone() for c, t, _ in states]
    back()
    for M in range(2, M_MAX + 1):
        got = ex.decode_batch([c for c, _, _ in states[:M]], [t for _, t, _ in states[:M]]).clone()
        back()
        if not all(torch.equal(a, b) for a, b in zip(got, single)):  #the logits are finite, so equal values = equal bits up to the sign of zero
            return False
    return True
