"""Executor: runs one forward for one request, always in the oracle's shape

prefill: one chunk of up to 128 tokens through the normal model forward on the request's own
cache. this is the oracle's own call (reference/oracle.py), so its bits are the oracle's

decode: the lean forward of engine/lean.py replayed as CUDA graphs. Every layer has one graph
for part A and one for part B, plus one graph for the embedding and one for the final norm and
lm_head. The KV append and attention run eagerly between part A and part B because their
shapes grow with the cache. The graphs are chained: part A of layer i+1 reads the output buffer
of part B of layer i, so nothing is copied between layers. They share one memory pool and are
captured in the order they run. What changes every step (token id, cos, sin, attention output)
is copied into fixed input buffers before the replay

Without cuda (cpu tests) the same buffers are used in the same order, the parts just run
eagerly and copy thier results into the buffers
"""
import torch

from engine.kvcache import add_kv, block_kv, new_kv
from engine.lean import Lean, append_kv, hf_attention, part_a, part_b, rope_table
from reference.oracle import decode_one, prefill_chunk


def capture(fn, pool, s):
    # s: one side stream for the warmup of every part. pytorch keeps a cublas workspace for each
    # stream that runs a matmul (8.125 MiB on a T4) and hands out new streams from a pool of 32,
    # so a new stream per part held about 260 MiB more than needed
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):  # warmup on a side stream, like the pytorch docs ask
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, pool=pool):
        out = fn()
    return g, out


class EagerExecutor:
    # the oracle's own calls for both kinds of forward, no graphs. the cpu tests run fake models with it
    def __init__(self, model, device=None, last_row_only=False):
        self.model = model
        self.device = model.device if device is None else torch.device(device)
        self.last_row_only = last_row_only  # lm_head variant of the first token, the default is the oracle's

    def new_cache(self):
        return new_kv(self.model)

    @torch.no_grad()
    def prefill(self, cache, ids):
        # ids: up to 128 prompt tokens on the device. returns the logits row of the last one
        return prefill_chunk(self.model, cache, ids, self.last_row_only)

    @torch.no_grad()
    def decode(self, cache, token):
        return decode_one(self.model, cache, token, self.device)

    # the prefix cache stores and loads full blocks through these two
    def block(self, cache, j):
        return block_kv(cache, j)

    def load(self, cache, kv):
        add_kv(cache, kv)


class LeanExecutor(EagerExecutor):
    # the same decode as the graphs run, launched op by op. it shows what the graphs alone give
    def __init__(self, model, device=None, last_row_only=False):
        super().__init__(model, device, last_row_only)
        self.lean = Lean(model)

    def decode(self, cache, token):
        return self.lean.decode(cache, token)


class GraphExecutor(EagerExecutor):
    def __init__(self, model, device=None, graphs=None, n=1024, last_row_only=False):
        super().__init__(model, device, last_row_only)
        self.graphs = self.device.type == "cuda" if graphs is None else graphs
        self.cos, self.sin = rope_table(model, n)
        self.batches = {}  # M -> BatchDecode, only made when the batched switch is on
        self.keep = []  # every graph and every output buffer, later graphs read the buffers of earlier ones
        with torch.no_grad():
            self.build()


    def part(self, fn):
        # returns (run, outputs). run() writes new values into the same output tensors
        if self.graphs:
            g, out = capture(fn, self.pool, self.side)
            self.keep.append(g)
            run = g.replay
        else:
            out = fn()
            run = lambda: [o.copy_(x) for o, x in zip(out, fn())]
        self.keep.append(out)
        return run, out

    def build(self):
        m = self.model.model
        self.pool = torch.cuda.graph_pool_handle() if self.graphs else None
        self.side = torch.cuda.Stream() if self.graphs else None
        # fixed inputs, outside the pool
        self.ids = torch.zeros(1, 1, dtype=torch.long, device=self.device)
        self.cos_in = self.cos[:, :1].clone()
        self.sin_in = self.sin[:, :1].clone()
        self.att_in = torch.zeros(1, 1, self.model.config.hidden_size, dtype=self.model.dtype, device=self.device)

        self.embed, (h,) = self.part(lambda: (m.embed_tokens(self.ids),))
        self.hs = [h]  # hs[i] is the input of layer i, hs[i + 1] its output
        self.layers = []
        for layer in m.layers:
            run_a, qkv = self.part(lambda layer=layer, h=h: part_a(layer, h, self.cos_in, self.sin_in))
            run_b, (h,) = self.part(lambda layer=layer, h=h: (part_b(layer, h, self.att_in),))
            self.layers.append((layer, run_a, qkv, run_b))
            self.hs.append(h)
        self.head, (self.logits,) = self.part(lambda h=h: (self.model.lm_head(m.norm(h)),))


    def rope(self, p, n=1):
        # cos and sin of the n positions from p on
        if p + n > self.cos.shape[1]:
            self.cos, self.sin = rope_table(self.model, 2 * (p + n))  #a longer request than planned, only the table grows
        return self.cos[:, p:p + n], self.sin[:, p:p + n]

    @torch.no_grad()
    def decode(self, cache, token):
        cos, sin = self.rope(cache.get_seq_length())
        self.ids.fill_(token)
        self.cos_in.copy_(cos)
        self.sin_in.copy_(sin)
        self.embed()
        for i, (layer, run_a, (q, k, v), run_b) in enumerate(self.layers):
            run_a()
            keys, values = append_kv(cache.layers[i], k, v)  # cat copies k and v, the buffers are free again
            self.att_in.copy_(hf_attention(layer.self_attn, q, keys, values))
            run_b()
        self.head()
        # a view of the fixed buffer: the next decode overwrites it, so read it right away
        return self.logits[0, -1]


    # forwards for several requests (engine/batch.py), class G
    @torch.no_grad()
    def build_batches(self):
        from engine.batch import M_MAX, BatchDecode  # only needed with the switch on
        for M in range(2, M_MAX + 1):
            if M not in self.batches:
                self.batches[M] = BatchDecode(self, M)

    def decode_batch(self, caches, tokens):
        self.build_batches()
        return self.batches[len(caches)].run(caches, tokens)

    def mixed(self, cache, ids, caches, tokens):
        from engine.batch import mixed_step
        return mixed_step(self, cache, ids, caches, tokens)
