"""KV manager, the part that belongs to each request

Every active request owns its cache: a Transformers DynamicCache with 28 layers, K and V of shape
[1, 2, L, 128] each, grown by torch.cat on every forward. That is the cache class and the layout the
oracle uses, so attention sees the same tensors as in the oracle run. Prefill chunks go through the
model forward with the request's own cache object and the graph decode reads and appends the same
tensors (append_kv in engine/lean.py). Nothing is shared between two requests and a finished request
just drops its cache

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
from reference.oracle import new_cache


def new_kv(model):
    return new_cache(model)  # the oracle's own cache, so the layout can not drift from it

def kv_len(cache):
    return cache.get_seq_length()

def kv_mib(cache):
    #memory held by one request's K and V, read from the real tensors
    n = sum(l.keys.numel() * l.keys.element_size() + l.values.numel() * l.values.element_size()
            for l in cache.layers if l.is_initialized)
    return n / 2**20
