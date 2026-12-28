"""Adapter for the judge: make_engine(context, variant)

optimized: the engine core with the two-clock scheduler (TwoClockPolicy, G = GAP_MS) and the exact
prefix cache, on the graph executor
ablation: the same engine core and executor with the reference engine's order (BaselineOrderPolicy)
and no prefix cache, so it shows what the executor alone gives

build() makes an engine from the switches of engine/config.py, so each part can be turned off alone. The
two variants are two settings of it, the other names there are only for our own checks and the judge
never calls them

_SHARED keeps only what was compiled for the target model: the executors with the captured graphs
and fixed buffers. Every decode overwrites those buffers, so nothing from one request or one replay
reaches the next. Each call gets a fresh engine with an empty queue, no KV, an empty prefix cache
and a new trace. The target weights are only read, never changed
"""
import torch

from engine.config import NAMED, V1, setting
from engine.core import Engine
from engine.executor import GraphExecutor, LeanExecutor
from engine.kvcache import PrefixCache
from engine.policy import BaselineOrderPolicy, TwoClockPolicy
from reference.oracle import CHUNK


VARIANTS = ("optimized", "ablation")
# the scheduler's G, picked by sim/sweep.py on the colab costs (results/sim/sweep_colab.json): the
# highest lower worst-seed ratio of the two traces. the T4 sweep checks it later
GAP_MS = V1["gap_ms"]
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

def can_batch(ex, how):
    # "force" builds the batch graphs and runs them whatever their bits are, "auto" asks the self test once
    if how == "force":
        ex.build_batches()
        return True
    if not hasattr(ex, "batch_ok"):
        from engine.batch import self_test
        ex.batch_ok = self_test(ex)
    return ex.batch_ok


def build(context, **switches):
    unknown = set(switches) - set(V1)
    if unknown:
        raise ValueError(f"unknown switches: {sorted(unknown)}")
    s = {**V1, **switches}
    if (s["batched"] or s["mixed"]) and not (s["scheduler"] and s["graphs"]):
        raise ValueError("batched and mixed need the scheduler and the graph executor")
    if s["chunk_graphs"] and not s["graphs"]:
        raise ValueError("chunk_graphs needs the graph executor")
    if s["mixed"] % CHUNK:
        raise ValueError("a mixed chunk must be a multiple of 128 tokens, the prefix cache counts in full blocks")
    ex = executor(context, s["graphs"])
    if s["chunk_graphs"]:
        ex.build_chunk()  #only the first call captures them
    batched = bool(s["batched"]) and can_batch(ex, s["batched"])
    policy = BaselineOrderPolicy()
    if s["scheduler"]:
        policy = TwoClockPolicy(s["gap_ms"], per_stream_ms=s["per_stream_ms"], guess=s["guess"],
                                batched=batched, mixed=bool(s["mixed"]))
    return Engine(ex, policy, eos_id=getattr(context, "eos_id", None), max_active=getattr(context, "max_active", 8),
                  prefix=PrefixCache() if s["prefix"] else None, chunk_graphs=s["chunk_graphs"], batched=batched,
                  mixed=s["mixed"])


def make_engine(context, variant):
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant: {variant}")
    return build(context, **setting(variant))
