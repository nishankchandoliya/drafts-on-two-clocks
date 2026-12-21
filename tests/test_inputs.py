# checks for the input step and the env record, no gpu or network needed
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.prepare_inputs import prepare
from bench.env_check import check_inputs, model_info


class FakeTok:
    #one id per character, enough to test lengths and wrapping
    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 1000 for c in text]


def load():
    return json.loads((ROOT / "public-workloads.json").read_text(encoding="utf-8"))


def test_public_inputs_match_manifest():
    manifest = load()
    inputs = prepare(manifest, FakeTok())
    assert check_inputs(inputs, manifest) == []
    assert len(inputs["burst"]) == 12 and len(inputs["pressure"]) == 12
    assert sum(r["steady"] for r in inputs["pressure"]) == 4


def test_check_catches_bad_length():
    manifest = load()
    inputs = prepare(manifest, FakeTok())
    inputs["burst"][3]["prompt_ids"] = inputs["burst"][3]["prompt_ids"][:-1]
    probs = check_inputs(inputs, manifest)
    assert len(probs) == 1 and "b3" in probs[0]


def test_repeated_prompts_share_prefix():
    # same topic gives the same ids, so some prompts repeat or are prefixes of others
    b = {r["request_id"]: r["prompt_ids"] for r in prepare(load(), FakeTok())["burst"]}
    assert b["b8"] == b["b0"]
    assert b["b9"] == b["b1"][:256]


def test_model_info_on_tiny_qwen2():
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)
    model = Qwen2ForCausalLM(cfg).half().eval()
    info = model_info(model, torch)
    assert info["num_hidden_layers"] == 2 and info["head_dim"] == 8
    assert info["lm_head_tied"] is True
    assert info["dtype"] == "torch.float16"
