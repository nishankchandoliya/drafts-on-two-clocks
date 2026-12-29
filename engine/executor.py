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

prefill_graph: a chunk the same way, with a second chain of graphs whose parts have 128 rows (the
chunk_graphs switch). Attention gets the model's own mask and lm_head runs on all rows like in the
oracle's call. The last chunk of a prompt has 1 to 128 tokens and there are not 128 chains. The parts work
row by row, so a shorter chunk can use graphs with more rows and nobody reads the extra ones. But the
matrix library takes another kernel for some sizes and then the bits change. Audit T11 found the numbers of
rows that keep the bits: ROWS. Up to 16 tokens go through prefill: the mean in the RMSNorm shares its threads
between the rows, so it adds up in another order for 1 to 3, 4 to 7, 8 to 15 and from 16 rows on
(setReduceConfig in pytorch's Reduce.cuh). build_chunks() checks one length of every chain again on the gpu
it runs on and a chain with other bits is not used either

Without cuda (cpu tests) the same buffers are used in the same order, the parts just run
eagerly and copy thier results into the buffers
"""
import torch
from transformers.masking_utils import create_causal_mask

from engine.kvcache import add_kv, block_kv, copy_kv, cut_kv, new_kv
from engine.lean import Lean, append_kv, hf_attention, part_a, part_b, rope_table
from reference.oracle import CHUNK, decode_one, prefill_chunk

# rows of the chunk graphs. a chunk of n tokens takes the first one that is not smaller
ROWS = (27, 32, 50, 52, 58, 64, 78, 100, 104, 128)

def rows_for(n):
    if n <= 16:
        return None  # no graphs, extra rows change the sums in the RMSNorm there
    return 58 if n == 51 else next(R for R in ROWS if R >= n)  # 52 rows have other bits, only 52 tokens need them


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

def chunk_mask(model, cache, h):
    # the mask model(...) makes for a chunk with the embeddings h. None for a first chunk, there
    # the attention function sets is_causal itself
    n, past = h.shape[1], cache.get_seq_length()
    return create_causal_mask(config=model.config, inputs_embeds=h, attention_mask=None, past_key_values=cache,
                              position_ids=torch.arange(past, past + n, device=h.device)[None])


class Chain:
    """The graphs of one kind of forward in the order they run: embedding, part A and part B of every
    layer, head. Made for `batch` sequences with n new tokens each and with its own fixed buffers"""

    def __init__(self, ex, batch, n):
        m, dev = ex.model.model, ex.device
        #fixed inputs, outside the pool
        self.ids = torch.zeros(batch, n, dtype=torch.long, device=dev)
        self.cos, self.sin = (x.repeat(batch, 1, 1) for x in ex.rope(0, n))  # every sequence has its own positions
        self.att = torch.zeros(batch, n, ex.model.config.hidden_size, dtype=ex.model.dtype, device=dev)

        self.embed, (h,) = ex.part(lambda: (m.embed_tokens(self.ids),))
        self.hs = [h]  # hs[i] is the input of layer i, hs[i + 1] its output
        self.layers = []
        for layer in m.layers:
            run_a, qkv = ex.part(lambda layer=layer, h=h: part_a(layer, h, self.cos, self.sin))
            run_b, (h,) = ex.part(lambda layer=layer, h=h: (part_b(layer, h, self.att),))
            self.layers.append((layer, run_a, qkv, run_b))
            self.hs.append(h)
        self.head, (self.logits,) = ex.part(lambda h=h: (ex.model.lm_head(m.norm(h)),))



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

    def copy(self, cache):
        return copy_kv(cache, self.new_cache())

    def cut(self, cache, n):
        cut_kv(cache, n)

    def build_verify(self, k):
        pass  #nothing to capture here

    @torch.no_grad()
    def verify(self, cache, tokens):
        # the last token and some draft tokens in one forward, returns the logits of every row
        ids = torch.tensor([tokens], dtype=torch.long, device=self.device)
        return self.model(input_ids=ids, past_key_values=cache, use_cache=True).logits[0]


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
        self.chunks = {}  # rows -> the chain for a prefill chunk, only made when the chunk_graphs switch is on
        self.bad = None   # the chains of build_chunks() that failed the check, usually none
        self.batches = {}  # M -> BatchDecode, the same for the batched switch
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
        self.pool = torch.cuda.graph_pool_handle() if self.graphs else None
        self.side = torch.cuda.Stream() if self.graphs else None
        self.one = Chain(self, 1, 1)  #the decode: one request, one token


    def rope(self, p, n=1):
        # cos and sin of the n positions from p on
        if p + n > self.cos.shape[1]:
            self.cos, self.sin = rope_table(self.model, 2 * (p + n))  #a longer request than planned, only the table grows
        return self.cos[:, p:p + n], self.sin[:, p:p + n]

    @torch.no_grad()
    def decode(self, cache, token):
        # token: an int, or a tensor on the device when the cpu doesn't know it yet (engine/pipeline.py)
        c = self.one
        cos, sin = self.rope(cache.get_seq_length())
        c.ids.copy_(token) if torch.is_tensor(token) else c.ids.fill_(token)
        c.cos.copy_(cos)
        c.sin.copy_(sin)
        c.embed()
        for i, (layer, run_a, (q, k, v), run_b) in enumerate(c.layers):
            run_a()
            keys, values = append_kv(cache.layers[i], k, v)  # cat copies k and v, the buffers are free again
            c.att.copy_(hf_attention(layer.self_attn, q, keys, values))
            run_b()
        c.head()
        # a view of the fixed buffer: the next decode overwrites it, so read it right away
        return c.logits[0, -1]


    # prefill chunks as graphs, only with the chunk_graphs switch
    @torch.no_grad()
    def build_chunk(self, rows=CHUNK):
        if rows not in self.chunks:
            self.chunks[rows] = Chain(self, 1, rows)
        return self.chunks[rows]

    def build_chunks(self):
        #all of ROWS, each one checked once. the shortest length of a chain has the most extra rows
        if self.bad is None:
            self.bad = set()
            for R in ROWS:
                self.build_chunk(R)
                n = next(n for n in range(1, R + 1) if rows_for(n) == R)
                if not self.same_bits(n):
                    self.bad.add(R)
        return self.bad

    @torch.no_grad()
    def same_bits(self, n):
        # 5 tokens and then 3 chunks of n tokens, once through the model and once through the graphs. a wrong
        # sum changes only a few bits, so one chunk can look right by luck
        ids = torch.arange(100, 105 + 3 * n, device=self.device) % self.model.config.vocab_size
        out = []
        for f in (self.prefill, self.prefill_graph):
            c = self.new_cache()
            self.prefill(c, ids[:5])
            rows = [f(c, ids[s:s + n]).clone() for s in range(5, 5 + 3 * n, n)]
            out.append(rows + [x for l in c.layers for x in (l.keys, l.values)])
        return all(torch.equal(x, y) for x, y in zip(*out))

    def has_graph(self, n):
        #false: a chunk of n tokens goes through the model
        return rows_for(n) is not None and rows_for(n) not in (self.bad or ())

    @torch.no_grad()
    def prefill_graph(self, cache, ids, rows=None):
        n = len(ids)
        if rows is None:
            if not self.has_graph(n):
                return self.prefill(cache, ids)
            rows = rows_for(n)
        c = self.build_chunk(rows)
        cos, sin = self.rope(cache.get_seq_length(), n)
        c.ids[:, :n].copy_(ids[None])
        c.cos[:, :n].copy_(cos)
        c.sin[:, :n].copy_(sin)
        c.embed()
        mask = chunk_mask(self.model, cache, c.hs[0][:, :n])
        for i, (layer, run_a, (q, k, v), run_b) in enumerate(c.layers):
            run_a()
            keys, values = cache.update(k[:, :, :n], v[:, :, :n], i)  #the model's own call, it also starts an empty cache
            c.att[:, :n].copy_(hf_attention(layer.self_attn, q[:, :, :n], keys, values, mask))
            run_b()
        c.head()
        return c.logits[0, n - 1]  # a view like the one of decode

    def build_verify(self, k):
        for n in range(2, k + 2):
            self.build_chunk(n)

    def verify(self, cache, tokens):
        # draft tokens: one chain per number of rows, the same bits as the model call with that many tokens
        n = len(tokens)
        self.prefill_graph(cache, torch.tensor(tokens, dtype=torch.long, device=self.device), rows=n)
        return self.chunks[n].logits[0]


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
