"""Oracle: one request alone, 128-token prefill chunks, greedy argmax

This follows the brief. Each request runs by itself through the normal
Transformers forward. The prompt goes in as 128-token chunks, the first token
comes from the last row of the final chunk and every later token comes from a
one-token decode fed with the token before it. EOS is a normal token here
"""
import hashlib
import json
from pathlib import Path

import torch
from transformers import DynamicCache

CHUNK = 128


def new_cache(model):
    return DynamicCache(config=model.config)  # the same cache the model builds when none is passed


@torch.no_grad()
def prefill_chunk(model, cache, ids, last_row_only=False):
    # ids is a 1d long tensor on the model device with at most CHUNK tokens
    # logits_to_keep=0 means "all rows", which is what a plain model(...) call does
    out = model(input_ids=ids[None], past_key_values=cache, use_cache=True,
                logits_to_keep=1 if last_row_only else 0)
    return out.logits[0, -1]


@torch.no_grad()
def decode_one(model, cache, token, device):
    ids = torch.tensor([[token]], dtype=torch.long, device=device)
    out = model(input_ids=ids, past_key_values=cache, use_cache=True)
    return out.logits[0, -1]


def pick(row):
    return int(torch.argmax(row))  #first max index wins, so a tie goes to the lowest id


def run_one(model, prompt_ids, n_out, device, last_row_only=False, on_row=None):
    # on_row (optional) sees every logits row that picks a token, the audit uses it
    cache = new_cache(model)
    ids = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    for s in range(0, len(prompt_ids), CHUNK):
        row = prefill_chunk(model, cache, ids[s:s + CHUNK], last_row_only)
    tokens = []
    while True:
        if on_row:
            on_row(row)
        tokens.append(pick(row))  # the first one comes from the final chunk
        if len(tokens) == n_out:
            return tokens
        row = decode_one(model, cache, tokens[-1], device)



def cache_key(prompt_ids, n_out, last_row_only):
    h = hashlib.sha1(json.dumps(prompt_ids).encode()).hexdigest()[:16]
    return f"{h}_{len(prompt_ids)}_{n_out}_{'last' if last_row_only else 'all'}"


def oracle_tokens(model, reqs, device, cache_dir=None, last_row_only=False):
    """Oracle tokens for a list of requests, as {request_id: [token, ...]}

    cache_dir keeps results on disk for offline checks only. Use one folder per
    model and version. The timed engines never read it
    """
    out = {}
    cache_dir = Path(cache_dir) if cache_dir else None
    for r in reqs:
        f = None
        if cache_dir:
            f = cache_dir / (cache_key(r["prompt_ids"], r["output_tokens"], last_row_only) + ".json")
            if f.is_file():
                out[r["request_id"]] = json.loads(f.read_text())
                continue
        toks = run_one(model, r["prompt_ids"], r["output_tokens"], device, last_row_only)
        if f:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(toks))
        out[r["request_id"]] = toks
    return out
