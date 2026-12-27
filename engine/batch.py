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
from transformers.masking_utils import create_causal_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen2.modeling_qwen2 import eager_attention_forward

from engine.lean import append_kv, hf_attention, part_a, part_b

M_MAX = 8


class BatchDecode:
    def __init__(self, ex, M):
        self.ex, self.M = ex, M
        m, dev = ex.model.model, ex.device
        self.ids = torch.zeros(M, 1, dtype=torch.long, device=dev)
        self.cos = ex.cos[:, :1].repeat(M, 1, 1)  # every row has its own position
        self.sin = ex.sin[:, :1].repeat(M, 1, 1)
        self.att = torch.zeros(M, 1, ex.model.config.hidden_size, dtype=ex.model.dtype, device=dev)
        self.embed, (h,) = ex.part(lambda: (m.embed_tokens(self.ids),))
        self.layers = []
        for layer in m.layers:
            run_a, qkv = ex.part(lambda layer=layer, h=h: part_a(layer, h, self.cos, self.sin))
            run_b, (h,) = ex.part(lambda layer=layer, h=h: (part_b(layer, h, self.att),))
            self.layers.append((layer, run_a, qkv, run_b))
        self.head, (self.logits,) = ex.part(lambda h=h: (ex.model.lm_head(m.norm(h)),))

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
    # the mask the model makes for this chunk on its own
    mask = create_causal_mask(config=model.config, inputs_embeds=h[:, :c], attention_mask=None, past_key_values=cache,
                              position_ids=torch.arange(past, past + c, device=ex.device)[None])
    for i, layer in enumerate(m.layers):
        q, k, v = part_a(layer, h, cos, sin)
        att = layer.self_attn
        fn = ALL_ATTENTION_FUNCTIONS.get_interface(att.config._attn_implementation, eager_attention_forward)
        keys, values = cache.update(k[:, :, :c], v[:, :, :c], i)
        out, _ = fn(att, q[:, :, :c], keys, values, mask, dropout=0.0, scaling=att.scaling,
                    sliding_window=att.sliding_window)
        outs = [out.reshape(1, c, -1)]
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
