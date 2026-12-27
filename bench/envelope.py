"""Traces over the whole envelope of the brief, the same ones for the same seed

make_traces(n, seed) alternates burst and pressure traces. Inside each kind it first goes through the
edge counts (1, 2, 8, 9 and 24 requests, 5, 6, 12 and 24 on pressure) and it cycles through the release
patterns, so a small set already has every case. The rest is random:
- release: zero (all at 0), waves, irregular (any ms up to 1,500, not in order), late (any ms up to
  5,000) and idle (a few short requests, then nothing until the others come at 4,500 to 5,000 ms)
- prompt length: half of them on the chunk edges, the others uniform from 1 to 768
- outputs: 1 to 64 with extra weight on 1 and 64, steady streams 12 to 64
- content: windows of the public prompts, random ids, ids from the special end of the vocab, prompts
  that make EOS likely, identical prompts, shared prefixes (whole blocks or not) and near matches with
  one token changed early, in the middle or at the end

On pressure the 4 steady streams come at 0 and the offsets of the others count from the trigger. At
least one of them has offset 0, as the brief says

worst_traces() are the slowest traces the envelope allows, for the 90 s limit
"""
import random
from collections import Counter

EDGES = [1, 127, 128, 129, 255, 256, 767, 768]
RELEASES = ["zero", "waves", "irregular", "late", "idle"]
COUNTS = {"burst": [1, 2, 8, 9, 24], "pressure": [5, 6, 12, 24]}
EOS = 151643  # qwen2.5: ordinary tokens are below it, special and unused ids above


class Maker:
    def __init__(self, seed, vocab, text=None, eos=EOS):
        self.rng = random.Random(seed)
        self.vocab, self.eos = vocab, eos
        self.text = text  # token ids of the public prompts, or None

    def words(self, n):
        # n ids of normal text. without the public text (tiny vocab) random ids
        if self.text and n <= len(self.text):
            i = self.rng.randrange(len(self.text) - n + 1)
            return self.text[i:i + n]
        return self.rand(n)

    def rand(self, n):
        return [self.rng.randrange(min(self.vocab, EOS)) for _ in range(n)]

    def length(self):
        return self.rng.choice(EDGES) if self.rng.random() < 0.5 else self.rng.randint(1, 768)


    def fresh(self, n):
        rng = self.rng
        kind = rng.choices(["text", "random", "special", "eos"], [5, 3, 1, 2])[0]
        if kind == "text":
            return kind, self.words(n)
        if kind == "random":
            return kind, self.rand(n)
        if kind == "special":
            return kind, [rng.randrange(max(0, self.vocab - 293), self.vocab) for _ in range(n)]
        # a short text closed by EOS again and again, then the text once more: EOS is the likely next token
        one = self.words(rng.randint(4, 24))
        ids = (one + [self.eos]) * (768 // len(one) + 1)
        k = max(1, n // (len(one) + 1)) * (len(one) + 1) - 1  #stop right before an EOS
        return kind, ids[:min(k, 768)]

    def prompt(self, pool, n=None):
        # pool: the prompts this trace already has
        rng = self.rng
        r = rng.random()
        if not pool or r > 0.45 or n:
            return self.fresh(n or self.length())
        base = rng.choice(pool)
        if r < 0.12:
            return "identical", list(base)
        if r < 0.3:
            if rng.random() < 0.5 and len(base) >= 128:
                kind, k = "aligned", 128 * rng.randint(1, len(base) // 128)
            else:
                kind, k = "nonaligned", rng.randint(1, len(base))
                if k % 128 == 0:
                    k -= 1
            return kind, base[:k] + self.words(rng.randint(0, 768 - k))
        where = rng.choice(["early", "middle", "last"])
        i = {"early": rng.randrange(min(8, len(base))), "middle": len(base) // 2, "last": len(base) - 1}[where]
        near = list(base)
        near[i] = (near[i] + rng.randint(1, self.vocab - 1)) % self.vocab  #always another id
        return "near-" + where, near

    def outputs(self, lo=1):
        r = self.rng.random()
        return lo if r < 0.12 else 64 if r < 0.24 else self.rng.randint(lo, 64)



    def releases(self, how, n):
        rng = self.rng
        if how == "waves":
            step, size = rng.choice([40, 80, 200, 700]), rng.randint(2, 6)
            return [min(5000, step * (i // size)) for i in range(n)]
        if how == "irregular":
            return [rng.randint(0, 1500) for _ in range(n)]
        if how == "late":
            return [rng.randint(0, 5000) for _ in range(n)]
        if how == "idle":
            return [0] + [rng.randint(4500, 5000) for _ in range(n - 1)]
        return [0] * n

    def trace(self, kind, how, n):
        rng = self.rng
        pool, reqs = [], []

        def add(rid, t, out, size=None):
            content, ids = self.prompt(pool, size)
            pool.append(ids)
            reqs.append({"request_id": rid, "arrival_ms": t, "prompt_ids": ids, "output_tokens": out,
                         "content": content})

        n_other = n - 4 if kind == "pressure" else n
        if kind == "pressure":
            for i in range(4):
                add(f"s{i}", 0, rng.randint(12, 16) if how == "idle" else self.outputs(12))
                reqs[-1]["steady"] = True
        for i, t in enumerate(self.releases(how, n_other)):
            if how == "idle" and i == 0:
                add(f"r{i}", t, rng.randint(1, 8), rng.randint(1, 256))  # done long before the rest comes
            else:
                add(f"r{i}", t, self.outputs())
        if kind == "pressure":
            for r in reqs[4:]:
                r["steady"] = False
            reqs[4 + rng.randrange(n_other)]["arrival_ms"] = 0  #one has to come with the trigger
        return {"kind": kind, "release": how, "requests": reqs}



def make_traces(n, seed=0, vocab=151936, text=None, eos=EOS):
    m = Maker(seed, vocab, text, eos)
    out = []
    for i in range(n):
        kind, j = ("burst", "pressure")[i % 2], i // 2
        edge = COUNTS[kind]
        count = edge[j] if j < len(edge) else m.rng.randint(edge[0], 24)
        tr = m.trace(kind, RELEASES[j % len(RELEASES)], count)
        tr["name"] = f"{kind[0]}{j}"
        out.append(tr)
    return out


def worst_traces(seed=0, vocab=151936):
    # 24 prompts of 768 tokens with 64 outputs each and no common start: nothing to reuse, the most work posible
    m = Maker(seed, vocab)
    out = []
    for name, kind, late in (("worst-zero", "burst", 0), ("worst-late", "burst", 5000),
                             ("worst-pressure", "pressure", 5000)):
        reqs = [{"request_id": f"w{i}", "arrival_ms": late, "prompt_ids": m.rand(768), "output_tokens": 64,
                 "content": "random"} for i in range(24)]
        if kind == "pressure":
            for i, r in enumerate(reqs):
                r["steady"] = i < 4
                if i < 5:
                    r["arrival_ms"] = 0  #the streams and one request that comes with the trigger
        out.append({"name": name, "kind": kind, "release": "zero" if not late else "late", "requests": reqs})
    return out


def coverage(traces):
    # how many traces or requests hit each case, the tests want every one of them
    c = Counter()
    for tr in traces:
        reqs = tr["requests"]
        c[f"{tr['kind']} {tr['release']}"] += 1
        c[f"{tr['kind']} count {len(reqs)}"] += 1
        c["more than 8 requests"] += len(reqs) > 8
        for r in reqs:
            n, out = len(r["prompt_ids"]), r["output_tokens"]
            c[f"content {r['content']}"] += 1
            c["prompt edge" if n in EDGES else "prompt other"] += 1
            if n in EDGES:
                c[f"prompt {n}"] += 1
            if out in (1, 64):
                c[f"output {out}"] += 1
    return dict(c)
