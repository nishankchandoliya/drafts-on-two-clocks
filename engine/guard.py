"""Margin guard: a token from a class G forward is committed only when the drift can not have changed it

The logits of a class G forward are off by at most d (audit T6, T7 and T9: about 3 fp16 steps of the top logit
and at most 0.05). The best logit can lose d and the second one can win d, so a token is safe if its margin
top1 - top2 is more than 2 d. That is the limit here: 6 steps. d is the largest drift we measured and not a
proof, so check() counts the tokens that got through and turn out wrong in a later replay

A token under the limit costs a replay: the KV goes back to its clean part and the request runs again from
there with single forwards in the oracle's shape, fed with its committed tokens. The row at the end is the
oracle's row bit for bit, so it gives the exact token and the request is clean again. A stream that was
tainted for n tokens needs n decodes for that and gets no new token meanwhile

Every event goes into the trace: request, index of the token, its margin in steps, forwards of the replay. So do
the numbers of tokens that check() saw again and of the wrong ones (slips)
"""
import torch

from reference.oracle import CHUNK


def margins(rows):
    """[(top token, margin to the second one in floating point steps of the top logit)] per row, one sync"""
    v, i = torch.topk(rows.float(), 2, dim=-1)
    step = torch.finfo(rows.dtype).eps * 2.0 ** torch.floor(torch.log2(v[:, 0].abs().clamp(min=1e-9)))
    got = torch.stack([i[:, 0].double(), ((v[:, 0] - v[:, 1]) / step).double()], dim=1).tolist()
    return [(int(t), m) for t, m in got]



class Guard:
    def __init__(self, steps=6):
        self.steps = steps

    def keep(self, eng, r, rows, guesses):
        # tokens to commit from r's rows in order. it goes on to the next row only while the token is the
        # draft token that row was fed with (guesses, None for the last row)
        toks = []
        for (tok, m), guess in zip(margins(rows), guesses):
            if m <= self.steps:  # a tie has margin 0, so ties always end up here
                self.cut(eng, r, len(r.out) + len(toks), m)
                break
            toks.append(tok)
            if tok != guess:
                break
        return toks


    def keep_all(self, eng, rs, rows):
        # one row per request (batched and mixed forwards)
        out = []
        for r, (tok, m) in zip(rs, margins(rows)):
            if r.in_prefill():
                out.append([])
            elif m <= self.steps:
                self.cut(eng, r, len(r.out), m)
                out.append([])
            else:
                out.append([tok])
        return out

    def cut(self, eng, r, index, m):
        n = r.clean
        r.done = min(n, r.n_prompt)
        r.fed = n - r.done
        if n:
            eng.ex.cut(r.cache, n)
        else:
            r.cache = eng.ex.new_cache()
        r.replay = True
        chunks = -(-(r.n_prompt - r.done) // CHUNK)
        forwards = chunks + max(0, index - r.fed)
        eng.trace.events.append({"req": r.rid, "token": index, "margin": round(m, 2), "forwards": forwards})
        eng.trace.counts["guard_events"] += 1
        eng.trace.counts["replay_forwards"] += forwards


    def check(self, eng, r, tok):
        eng.trace.counts["guard_checked"] += 1
        eng.trace.counts["guard_slips"] += tok != r.out[r.fed]
