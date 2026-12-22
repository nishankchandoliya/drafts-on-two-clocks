# small helpers for cpu tests: a tiny random qwen2 and fake models with fixed logits
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def tiny_qwen2(seed=0, vocab=256):
    # same layer types as the real model (gqa 4:2 heads, tied embeddings), just tiny
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                      tie_word_embeddings=True, attn_implementation="sdpa")
    return Qwen2ForCausalLM(cfg).float().eval()


class FakeRows:
    """Fake model that returns fixed logits rows

    rows[i] is the next-token row after the prompt plus i committed tokens.
    It counts positions per cache object, so several requests can share it
    """

    def __init__(self, rows, prompt_len):
        self.rows = torch.tensor(rows, dtype=torch.float32)
        self.prompt_len = prompt_len
        self.config = Qwen2Config(vocab_size=self.rows.shape[1], hidden_size=8, intermediate_size=8,
                                  num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)
        self.seen = {}  # id(cache) -> tokens seen

    def __call__(self, input_ids, past_key_values, use_cache=True, logits_to_keep=0):
        n = input_ids.shape[1]
        pos = self.seen.get(id(past_key_values), 0) + n
        self.seen[id(past_key_values)] = pos
        keep = n if logits_to_keep == 0 else logits_to_keep
        logits = torch.zeros(1, keep, self.rows.shape[1])
        if pos >= self.prompt_len:
            logits[0, -1] = self.rows[pos - self.prompt_len]
        return SimpleNamespace(logits=logits)


def run_all(engine, reqs, max_steps=10000):
    """Deliver every request in the first step, then step until all are done

    Returns tokens per request and, per step, how many tokens each request got
    """
    toks = {r["request_id"]: [] for r in reqs}
    per_step = []
    for i in range(max_steps):
        got = {}

        def emit(rid, tok):
            assert isinstance(tok, int)
            toks[rid].append(tok)
            got[rid] = got.get(rid, 0) + 1

        engine.step(reqs if i == 0 else [], emit)
        per_step.append(got)
        if all(len(toks[r["request_id"]]) >= r["output_tokens"] for r in reqs):
            return toks, per_step
    raise AssertionError("engine did not finish")
