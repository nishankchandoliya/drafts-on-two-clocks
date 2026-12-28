"""KV manager: the cache of each request and the prefix cache shared by the requests of one replay

Every active request owns its cache: a Transformers DynamicCache with 28 layers, K and V of shape
[1, 2, L, 128] each, grown by torch.cat on every forward. That is the cache class and the layout the
oracle uses, so attention sees the same tensors as in the oracle run. Prefill chunks go through the
model forward with the request's own cache object and the graph decode reads and appends the same
tensors (append_kv in engine/lean.py). Nothing is shared between two requests and a finished request
just drops its cache. The prefix cache (PrefixCache at the bottom) only hands out copies

why no paging: paged KV (PagedAttention in vLLM) avoids fragmentation when many requests share the
memory. Here at most 8 requests are active and the longest request the brief allows
(768 + 64 = 832 tokens) needs 28 x 2 x 2 x 832 x 128 x 2 bytes = 22.75 MiB, so 8 of them take about
182 MiB of the 16 GB on a T4. Paging would also need an attention kernel that reads blocks through a
table. That is not the kernel the oracle runs

Why no preallocation yet: test T5 showed that attention over views of preallocated [1, 2, 832, 128]
buffers gives the same bits, so it is allowed. It would only remove the copy inside cat, which moves
at most about 45 MiB per decode while every decode reads about 3.1 GB of weights. So it is not
neccessary for now. The profile of the graph decode in the cost table shows what the cat kernels cost
"""
from collections import OrderedDict

import torch

from reference.oracle import CHUNK, new_cache


def new_kv(model):
    return new_cache(model)  # the oracle's own cache, so the layout can not drift from it

def kv_len(cache):
    return cache.get_seq_length()

def kv_mib(cache):
    #memory held by one request's K and V, read from the real tensors
    n = sum(l.keys.numel() * l.keys.element_size() + l.values.numel() * l.values.element_size()
            for l in cache.layers if l.is_initialized)
    return n / 2**20



def block_kv(cache, j):
    # keys and values of block j (positions 128 j to 128 j + 127) of every layer, copied into two
    # [layers, 1, 2, 128, 128] tensors. one stack per kind instead of 56 small copies
    s = slice(j * CHUNK, (j + 1) * CHUNK)
    return (torch.stack([l.keys[:, :, s] for l in cache.layers]),
            torch.stack([l.values[:, :, s] for l in cache.layers]))

def add_kv(cache, kv):
    # appends one stored block to a request's cache with the cache's own update (torch.cat), so the
    # request gets a copy in the oracle's layout and the stored block is never shared
    keys, values = kv
    for i in range(keys.shape[0]):
        cache.update(keys[i], values[i], i)



def copy_kv(cache, new):
    # the same K and V in another cache, through the cache's own update like a loaded block
    for i, l in enumerate(cache.layers):
        new.update(l.keys, l.values, i)
    return new

def cut_kv(cache, n):
    # keeps the first n positions. a view is enough, the next forward copies it in its cat
    for l in cache.layers:
        l.keys, l.values = l.keys[:, :, :n], l.values[:, :, :n]



class PrefixCache:
    """Exact prefix cache: full 128-token blocks seen earlier in the same replay

    The oracle prefills every prompt in chunks of 128 from position 0. Two prompts that agree on
    blocks 0 to j run exactly the same chunk forwards up to block j (same tokens, same past, same
    shape), so they end up with the same K and V bit for bit (audit T1: the forward is
    deterministic). A later request can then copy those blocks instead of computing them. Only full
    blocks count: a partial final chunk has another shape and is always computed by its own request

    Key of block j: (key of block j - 1, the 128 token ids of block j). That is a hash chain. A dict
    compares the whole key on a hit, so the token tuples of every block up to j are compared too.
    A hash or a length alone is never trusted

    Per block it keeps K and V of all 28 layers (about 3.5 MiB in fp16) and the logits row of the
    block's last position, from the same all-rows lm_head call the oracle makes for a final chunk
    (audit T2). When a whole prompt is made of stored blocks the first token is the argmax of that
    row, without any forward

    Lifetime: one per engine, so it starts empty in every replay. At most `cap` blocks, the least
    recently used goes first. A block's parents are always marked used after it, so eviction takes
    leaves before the blocks they hang on
    """

    def __init__(self, cap=200):
        self.cap = cap
        self.blocks = OrderedDict()  # key -> (kv, logits row)

    def touch(self, key):
        while key is not None:  #the block, then its parent chain
            if key in self.blocks:
                self.blocks.move_to_end(key)
            key = key[0]

    def get(self, key):
        got = self.blocks.get(key)
        if got is not None:
            self.touch(key)
        return got

    def put(self, key, kv, row):
        self.blocks[key] = (kv, row)
        self.touch(key)
        while len(self.blocks) > self.cap:
            self.blocks.popitem(last=False)

    def mib(self):
        n = 0
        for (k, v), row in self.blocks.values():
            n += sum(t.numel() * t.element_size() for t in (k, v, row) if t is not None)
        return n / 2**20
