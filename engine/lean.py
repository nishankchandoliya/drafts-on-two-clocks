"""Lean decode forward: one new token for one request, same bits as model(...)

It calls the same modules and helper functions as Qwen2 in transformers 5.15.1 and
in the same order, so a decode step here gives exactly the logits and the KV that
the oracle's decode_one gives. Each layer is split in two parts whose shapes do not
depend on the KV length:

part A: input norm, q/k/v projections (with bias), rotary
part B: o_proj, residual, post norm, MLP, residual

Attention sits between the two parts and stays eager because its shape grows with
the cache. The cache is the request's own DynamicCache (prefill fills it through the
normal model forward) and decode appends to its tensors with torch.cat
"""
import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, eager_attention_forward


def rope_table(model, n):
    # cos and sin for positions 0 to n-1 from the model's own rotary module, in one call
    x = torch.zeros(1, 1, dtype=model.dtype, device=model.device)  # it only reads dtype and device of x
    pos = torch.arange(n, device=model.device)[None]
    return model.model.rotary_emb(x, pos)  # two [1, n, head_dim] tensors

def part_a(layer, h, cos, sin):
    x = layer.input_layernorm(h)
    att = layer.self_attn
    shape = (*h.shape[:-1], -1, att.head_dim)
    q = att.q_proj(x).view(shape).transpose(1, 2)
    k = att.k_proj(x).view(shape).transpose(1, 2)
    v = att.v_proj(x).view(shape).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    return q, k, v

def append_kv(lay, k, v):
    #the same two lines as DynamicLayer.update, so the layout is the oracle's
    lay.keys = torch.cat([lay.keys, k], dim=-2)
    lay.values = torch.cat([lay.values, v], dim=-2)
    return lay.keys, lay.values


def hf_attention(att, q, k, v, mask=None):
    # the attention function the model picks from its config (sdpa here) with the
    # arguments Qwen2Attention passes: dropout 0, its scaling and sliding window. one token
    # has no mask, a prefill chunk brings the model's own (chunk_mask in engine/executor.py)
    # the model also passes position_ids and use_cache, the sdpa function never reads
    # those two arguements (tests/test_lean.py checks it)
    fn = ALL_ATTENTION_FUNCTIONS.get_interface(att.config._attn_implementation, eager_attention_forward)
    out, _ = fn(att, q, k, v, mask, dropout=0.0, scaling=att.scaling, sliding_window=att.sliding_window)
    return out.reshape(q.shape[0], q.shape[2], -1).contiguous()  # [1, tokens, hidden], what o_proj gets

def part_b(layer, h, attn):
    h = h + layer.self_attn.o_proj(attn)
    return h + layer.mlp(layer.post_attention_layernorm(h))



class Lean:
    def __init__(self, model, n=1024):
        self.model = model
        self.cos, self.sin = rope_table(model, n)  # 1024 covers the longest request the brief allows (768 + 64)

    def rope(self, p):
        if p >= self.cos.shape[1]:
            self.cos, self.sin = rope_table(self.model, 2 * p)  #longer than planned, make a bigger table
        return self.cos[:, p:p + 1], self.sin[:, p:p + 1]

    @torch.no_grad()
    def decode(self, cache, token):
        m = self.model.model
        cos, sin = self.rope(cache.get_seq_length())  # position of the new token, same as the model
        h = m.embed_tokens(torch.tensor([[token]], dtype=torch.long, device=self.cos.device))
        for i, layer in enumerate(m.layers):
            q, k, v = part_a(layer, h, cos, sin)
            k, v = append_kv(cache.layers[i], k, v)
            h = part_b(layer, h, hf_attention(layer.self_attn, q, k, v))

        h = m.norm(h)
        # the model slices h[:, 0:] first (logits_to_keep=0), for one row that is the same tensor
        return self.model.lm_head(h)[0, -1]
