"""Adapter for the judge: make_engine(context, variant)

ablation: the engine core with the reference engine's order (BaselineOrderPolicy) on the graph
executor, so it shows what the executor alone gives
optimized: the two-clock scheduler, not written yet

_SHARED keeps only what was compiled for the target model: the executor with its captured graphs
and fixed buffers. Every decode overwrites those buffers, so nothing from one request or one replay
reaches the next. Each call gets a fresh engine with an empty queue, no KV and a new trace. The
target weights are only read, never changed
"""
import torch

from engine.core import Engine
from engine.executor import GraphExecutor
from engine.policy import BaselineOrderPolicy

VARIANTS = ("optimized", "ablation")
_SHARED = {}


def make_engine(context, variant):
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant: {variant}")
    if variant == "optimized":
        raise NotImplementedError("the optimized variant needs the two-clock scheduler")

    model = context.target
    device = torch.device(getattr(context, "device", None) or model.device)
    ex = _SHARED.get("executor")
    if ex is None or ex.model is not model or ex.device != device:  #the first call (warmup) builds it
        ex = _SHARED["executor"] = GraphExecutor(model, device)
    return Engine(ex, BaselineOrderPolicy(), eos_id=getattr(context, "eos_id", None),
                  max_active=getattr(context, "max_active", 8))
