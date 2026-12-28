"""Cost table: the measured times from bench/profile_costs.py turned into a cost per forward

Two ways to read it:
- grid (default): straight lines between the measured points, closest to the real numbers
- fit: the simple formulas the report shows, decode = a + b * kv and
  chunk = c0 + c1 * new + c2 * past + c3 * new * past (first chunks get their own fit,
  they run other attention kernels)
"""
import json

import numpy as np


def interp(x, xs, ys):
    return float(np.interp(x, xs, ys))  # flat outside the measured range

def between(rows, at):
    # wall_ms at a point, straight lines between the measured rows, one key after the other
    if not at:
        return rows[0]["wall_ms"]
    (k, x), *rest = at.items()
    vals = sorted({r[k] for r in rows})
    return interp(x, vals, [between([r for r in rows if r[k] == v], dict(rest)) for v in vals])


def lstsq(X, y):
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    err = np.abs(X @ coef - y) / y  #relative error at every measured point
    return [round(float(c), 6) for c in coef], round(float(err.max()), 4)


class Costs:
    def __init__(self, rec, use="wall_ms", how="grid", decode_use=None, decode_path=None):
        # decode_use lets decodes read another column than chunks, for "graph decode only" what-ifs.
        # decode_path takes the decode points from decode_paths instead ("model", "lean" or "graph")
        self.rec, self.use, self.how = rec, use, how
        self.memo = {}  # point() reads the same few points again and again
        pts = rec["decode_paths"][decode_path] if decode_path else rec["decode"]
        dec = sorted(pts, key=lambda r: r["kv"])
        self.dec_kv = [r["kv"] for r in dec]
        self.dec_ms = [r[decode_use or use] for r in dec]
        #chunk grid per mode: {past: (news, ms)}
        self.grid = {}
        for r in rec["chunk"]:
            if r["new"] > 1:  # a 1 token forward is a decode, the decode points cover it
                self.grid.setdefault(r["mode"], {}).setdefault(r["past"], []).append((r["new"], r[use]))
        for mode in self.grid:
            for p in self.grid[mode]:
                self.grid[mode][p].sort()

        small = rec["small"]
        self.commit_ms = small["argmax_item"]["wall_ms"] + rec["driver"]["per_commit_ms"]
        self.step_ms = rec["driver"]["per_step_ms"]
        self.admit_ms = small["prompt_to_device_768"]["wall_ms"] + small["new_cache"]["wall_ms"]
        self.fits = self.fit()

    def fit(self):
        out = {"decode": lstsq([[1, k] for k in self.dec_kv], self.dec_ms)}
        for mode, by_past in self.grid.items():
            first = by_past.get(0, [])
            if len(first) >= 2:
                out[f"chunk_first_{mode}"] = lstsq([[1, n] for n, _ in first], [m for _, m in first])
            later = [(n, p, m) for p, pts in by_past.items() if p > 0 for n, m in pts]
            # with one past length only (quick runs) the past terms cannot be fitted
            terms = (lambda n, p: [1, n, p, n * p]) if len({p for _, p, _ in later}) > 1 else (lambda n, p: [1, n])
            if len(later) >= 2:
                out[f"chunk_later_{mode}"] = lstsq([terms(n, p) for n, p, _ in later], [m for _, _, m in later])
        return out

    def shared(self, kind, **at):
        """A forward for several requests, from the "costs" part of audit/batch_bits.py put into the table as
        "partb". batch: one decode for n streams, kv is their mean KV length. mixed: a chunk of `new` tokens
        with `past` tokens before it that carries n decode rows"""
        return self.point("partb", kind, **at)

    def point(self, *part, **at):
        key = (*part, *at.values())
        if key not in self.memo:
            rows = self.rec
            for k in part:
                rows = rows[k]
            self.memo[key] = between(rows, at)
        return self.memo[key]

    def full_chunk(self, past):
        """A chunk of 128 tokens through the graphs, the "costs" part of audit/lean_bitwise.py --chunks
        put into the table as "chunk_graphs" """
        return self.point("chunk_graphs", past=past)

    def short_chunk(self, rows):
        # a shorter last chunk through the graph with that many rows, the "short_costs" part of the same file
        return self.point("short_chunks", rows=rows)

    def decode(self, kv):
        if self.how == "fit":
            a, b = self.fits["decode"][0]
            return a + b * kv
        return interp(kv, self.dec_kv, self.dec_ms)

    def chunk(self, new, past, all_rows=True):
        mode = "all_rows" if all_rows else "last_row"
        if self.how == "fit":
            if past == 0:
                c0, c1 = self.fits[f"chunk_first_{mode}"][0]
                return c0 + c1 * new
            c = self.fits[f"chunk_later_{mode}"][0] + [0.0, 0.0]
            return c[0] + c[1] * new + c[2] * past + c[3] * new * past
        by_past = self.grid[mode]
        pasts = sorted(by_past)
        at = lambda p: interp(new, [n for n, _ in by_past[p]], [m for _, m in by_past[p]])
        if past == 0 or len(pasts) == 1:
            return at(pasts[0])
        later = [p for p in pasts if p > 0]  # first chunks run other kernels, so they are not mixed in
        if past <= later[0] or len(later) == 1:
            return at(later[0])
        if past >= later[-1]:
            return at(later[-1])
        hi = next(p for p in later if p >= past)
        lo = later[later.index(hi) - 1]
        w = (past - lo) / (hi - lo)
        return (1 - w) * at(lo) + w * at(hi)

    def forward(self, new, past, all_rows=True):
        # what the model call costs: one token is a decode, more tokens a prefill chunk
        return self.decode(past) if new == 1 else self.chunk(new, past, all_rows)


def load(path, use="wall_ms", how="grid"):
    with open(path) as f:
        return Costs(json.load(f), use, how)
