"""Adapter for the judge: make_engine(context, variant)

optimized: the engine core with the reference engine's order (BaselineOrderPolicy) and the exact prefix
cache, every forward replayed as cuda graphs: decodes and all prefill chunks
ablation: the same engine without the graphs. Decodes run the same lean forward op by op and chunks go
through the model, so the two variants show what the graph executor gives

build() makes an engine from the switches of engine/config.py, so each part can be turned on or off alone. The
two variants are two settings of it, the other names there are only for our own checks and the judge
never calls them

_SHARED keeps only what was compiled for the target model: the executors with the captured graphs
and fixed buffers. Every forward overwrites those buffers, so nothing from one request or one replay
reaches the next. Each call gets a fresh engine with an empty queue, no KV, an empty prefix cache
and a new trace. The target weights are only read, never changed
"""
import torch

from engine.config import NAMED, V1, same_bits, setting
from engine.core import Engine
from engine.draft import K_MAX, ModelDraft, PromptLookup, load_draft
from engine.executor import GraphExecutor, LeanExecutor
from engine.guard import Guard
from engine.kvcache import PrefixCache
from engine.pipeline import PipeEngine
from engine.policy import BaselineOrderPolicy, TwoClockPolicy
from reference.oracle import CHUNK


VARIANTS = ("optimized", "ablation")
DEV = [n for n in NAMED if n not in VARIANTS]
_SHARED = {}


def executor(context, graphs=True):
    model = context.target
    device = torch.device(getattr(context, "device", None) or model.device)
    key = "executor" if graphs else "lean"
    ex = _SHARED.get(key)
    if ex is None or ex.model is not model or ex.device != device:  #the first call (warmup) builds it
        ex = _SHARED[key] = (GraphExecutor if graphs else LeanExecutor)(model, device)
    return ex

def draft_executor(context, device):
    # the 0.5B model with its own decode graphs, loaded by the first engine that drafts with it
    ex = _SHARED.get("draft")
    given = getattr(context, "draft", None)
    if ex is None or ex.device != device or (given is not None and ex.model is not given):
        ex = _SHARED["draft"] = GraphExecutor(given or load_draft(context.target, device), device)
    return ex

def can_batch(ex, how):
    # "force" builds the batch graphs and runs them whatever their bits are, "auto" asks the self test once
    if how == "force":
        ex.build_batches()
        return True
    if not hasattr(ex, "batch_ok"):
        from engine.batch import self_test
        ex.batch_ok = self_test(ex)
    return ex.batch_ok


def check(s):
    shared = s["batched"] or s["mixed"]
    if shared and not (s["scheduler"] and s["graphs"]):
        raise ValueError("batched and mixed need the scheduler and the graph executor")
    if s["chunk_graphs"] and not s["graphs"]:
        raise ValueError("chunk_graphs needs the graph executor")
    if s["mixed"] % CHUNK:
        raise ValueError("a mixed chunk must be a multiple of 128 tokens, the prefix cache counts in full blocks")
    if bool(s["lookup"]) + bool(s["draft"]) + bool(shared) > 1:
        raise ValueError("lookup, draft and batched forwards don't work together")
    if max(s["lookup"], s["draft"]) > K_MAX:
        raise ValueError(f"at most {K_MAX} draft tokens, a request may get 8 tokens per step")
    if s["pipeline"] and (s["scheduler"] or not s["graphs"] or not same_bits(s)):
        raise ValueError("pipeline needs the reference order, the graphs and only forwards of one known token")


def build(context, **switches):
    unknown = set(switches) - set(V1)
    if unknown:
        raise ValueError(f"unknown switches: {sorted(unknown)}")
    s = {**V1, **switches}
    check(s)
    ex = executor(context, s["graphs"])
    if s["chunk_graphs"]:
        ex.build_chunk() if s["chunk_graphs"] == "full" else ex.build_chunks()  #only the first call captures them
    if s["lookup"] or s["draft"]:
        ex.build_verify(max(s["lookup"], s["draft"]))
    batched = bool(s["batched"]) and can_batch(ex, s["batched"])
    policy = BaselineOrderPolicy()
    if s["scheduler"]:
        policy = TwoClockPolicy(s["gap_ms"], per_stream_ms=s["per_stream_ms"], guess=s["guess"],
                                batched=batched, mixed=bool(s["mixed"]))
    drafts = PromptLookup(s["lookup"]) if s["lookup"] else None
    if s["draft"]:
        drafts = ModelDraft(draft_executor(context, ex.device), s["draft"])
    make = PipeEngine if s["pipeline"] else Engine
    return make(ex, policy, eos_id=getattr(context, "eos_id", None), max_active=getattr(context, "max_active", 8),
                prefix=PrefixCache() if s["prefix"] else None, chunk_graphs=s["chunk_graphs"], batched=batched,
                mixed=s["mixed"], guard=Guard(s["guard"]) if s["guard"] else None, drafts=drafts, twins=s["twins"])


def make_engine(context, variant):
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant: {variant}")
    return build(context, **setting(variant))
