"""Adapter for the judge: make_engine(context, variant)

optimized: the engine core with the two-clock scheduler (TwoClockPolicy, G = GAP_MS) and the exact
prefix cache, on the graph executor
ablation: the same engine core and executor with the reference engine's order (BaselineOrderPolicy)
and no prefix cache, so it shows what the executor alone gives

build() has one switch per part, so each part can be turned off alone. The two variants are two
settings of it. DEV names the other settings, they are only for our own checks
(bench/run_practice.py --variants ...), the judge never calls them

_SHARED keeps only what was compiled for the target model: the executor with its captured graphs
and fixed buffers. Every decode overwrites those buffers, so nothing from one request or one replay
reaches the next. Each call gets a fresh engine with an empty queue, no KV, an empty prefix cache
and a new trace. The target weights are only read, never changed
"""
import torch

from engine.core import Engine
from engine.executor import GraphExecutor
from engine.kvcache import PrefixCache
from engine.policy import BaselineOrderPolicy, TwoClockPolicy


VARIANTS = ("optimized", "ablation")
# the scheduler's G, picked by sim/sweep.py on the colab costs (results/sim/sweep_colab.json): the
# highest lower worst-seed ratio of the two traces. the T4 sweep checks it later
GAP_MS = 210
DEV = {"no-prefix": dict(prefix=False), "no-sched": dict(scheduler=False)}
_SHARED = {}


def executor(context):
    model = context.target
    device = torch.device(getattr(context, "device", None) or model.device)
    ex = _SHARED.get("executor")
    if ex is None or ex.model is not model or ex.device != device:  #the first call (warmup) builds it
        ex = _SHARED["executor"] = GraphExecutor(model, device)
    return ex

def build(context, scheduler=True, prefix=True, gap_ms=GAP_MS):
    policy = TwoClockPolicy(gap_ms) if scheduler else BaselineOrderPolicy()
    return Engine(executor(context), policy, eos_id=getattr(context, "eos_id", None),
                  max_active=getattr(context, "max_active", 8), prefix=PrefixCache() if prefix else None)


def make_engine(context, variant):
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant: {variant}")
    if variant == "optimized":
        return build(context)
    return build(context, scheduler=False, prefix=False)
