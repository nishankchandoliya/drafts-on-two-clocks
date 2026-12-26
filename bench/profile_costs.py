"""Cost table on one T4: how long each kind of forward takes, measured the way the engine runs it

  python bench/profile_costs.py            # writes results/costs/<place>_costs.json

For every point three numbers are kept (median over --repeat runs, after one warmup):
- host_ms: time until the python call returns (cpu side, kernels only queued)
- wall_ms: same call followed by a synchronize, what a step really waits for
- gpu_ms: gpu time with the launch gaps hidden. a long sleep kernel goes first, so the
  cpu queues the forward while the gpu is still busy and the kernels then run back to back.
  the cpu can only queue about 1024 kernels ahead (a forward has 1300 to 1900), after that a
  launch waits for a free slot. so queue_ms_under_sleep is longer than sleep_ms, that is expected.
  the kernels still run back to back as long as the cpu refills the queue faster than the gpu empties it

Points: decode by kv length, prefill chunk by new tokens and past length (all rows and last
row only), argmax with .item(), copying a prompt to the gpu and the driver's own cost per step.
decode_paths times the same decode three ways at every kv length: model(...), the lean forward
(engine/lean.py) and the lean forward as CUDA graphs (engine/executor.py)

  python bench/profile_costs.py --only-paths   # only decode_paths, added to the existing table file
"""
import argparse
import json
import platform
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from bench.env_check import TARGET, TARGET_REVISION, where
from reference.oracle import CHUNK, new_cache, prefill_chunk

DECODE_KV = [1, 32, 128, 256, 384, 512, 640, 768, 831]
CHUNK_NEW = [1, 8, 16, 32, 64, 96, 128]
CHUNK_PAST = [0, 128, 256, 384, 512, 640]
SLEEP_CYCLES = 200_000_000  # about 0.13 s on a T4


def lib_versions():
    out = {"python": platform.python_version()}
    for name in ("torch", "transformers", "numpy", "matplotlib", "pytest", "torchvision", "accelerate"):
        try:
            out[name] = __import__(name).__version__
        except Exception:
            out[name] = None
    return out

def sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def timed(fn, device, repeat, reset=None, gpu_time=True):
    """Run fn() once to warm up, then repeat times. reset() puts the state back after evrey call"""
    on_gpu = device.startswith("cuda") and gpu_time
    fn()
    if reset:
        reset()
    host, wall, gpu = [], [], []
    for _ in range(repeat):
        sync(device)
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        sync(device)
        t2 = time.perf_counter()
        host.append((t1 - t0) * 1000)
        wall.append((t2 - t0) * 1000)
        if reset:
            reset()
    if on_gpu:
        for _ in range(3):
            e0, a, b = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            sync(device)
            e0.record()
            torch.cuda._sleep(SLEEP_CYCLES)
            a.record()
            t0 = time.perf_counter()
            fn()
            q = (time.perf_counter() - t0) * 1000  #queueing time, see the note at the top
            b.record()
            sync(device)
            gpu.append((a.elapsed_time(b), q, e0.elapsed_time(a)))
            if reset:
                reset()
    med = lambda xs: round(statistics.median(xs), 4)
    row = {"host_ms": med(host), "wall_ms": med(wall), "wall_min_ms": round(min(wall), 4)}
    if gpu:
        row["gpu_ms"] = med([g[0] for g in gpu])
        row["queue_ms_under_sleep"] = med([g[1] for g in gpu])
        # _sleep spins a fixed count of sm clock cycles, so SLEEP_CYCLES / sleep_ms gives the clock
        row["sleep_ms"] = med([g[2] for g in gpu])
    return row



def queue_depth(device):
    """How many tiny kernels the cpu can queue behind a busy gpu before a launch blocks"""
    if not device.startswith("cuda"):
        return "skipped, needs cuda"
    x = torch.zeros(1, device=device)
    x.add_(1)  # first launch loads the kernel and can wait for the gpu, keep it out of the loop
    sync(device)
    out = []
    for n in (256, 512, 900, 1000, 1100, 1300, 2000):
        e0, a = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        sync(device)
        e0.record()
        torch.cuda._sleep(SLEEP_CYCLES)
        a.record()
        t0 = time.perf_counter()
        for _ in range(n):
            x.add_(1)  # one kernel each
        q = (time.perf_counter() - t0) * 1000
        sync(device)
        out.append({"kernels": n, "queue_ms": round(q, 3), "sleep_ms": round(e0.elapsed_time(a), 3)})
    return out


def filled_cache(model, ids, n):
    # cache after the first n prompt tokens, built with the oracle's own chunks
    cache = new_cache(model)
    for s in range(0, n, CHUNK):
        prefill_chunk(model, cache, ids[s:min(s + CHUNK, n)], last_row_only=True)
    return cache

def cut_back(cache, n):
    extra = cache.get_seq_length() - n
    if extra > 0:
        cache.crop(-extra)  # a negative value removes that many tokens from the end


@torch.no_grad()
def decode_points(model, ids, device, repeat, kv_list):
    rows = []
    tok = torch.tensor([[ids[0]]], device=device)
    for L in kv_list:
        cache = filled_cache(model, ids, L)
        row = timed(lambda: model(input_ids=tok, past_key_values=cache, use_cache=True), device, repeat,
                    reset=lambda: cut_back(cache, L))
        rows.append({"kv": L, **row})
        print(f"decode kv {L:4d}: wall {row['wall_ms']:.2f} ms, gpu {row.get('gpu_ms', '-')}", flush=True)
    return rows


@torch.no_grad()
def decode_paths(model, ids, device, repeat, kv_list):
    from engine.executor import GraphExecutor
    from engine.lean import Lean
    t0 = time.perf_counter()
    ex = GraphExecutor(model)
    sync(device)
    out = {"graphs": ex.graphs, "build_s": round(time.perf_counter() - t0, 2), "model": [], "lean": [], "graph": []}
    lean = Lean(model)
    tok = int(ids[0])
    t = torch.tensor([[tok]], device=device)
    fns = {"model": lambda c: model(input_ids=t, past_key_values=c, use_cache=True),
           "lean": lambda c: lean.decode(c, tok), "graph": lambda c: ex.decode(c, tok)}
    for L in kv_list:
        cache = filled_cache(model, ids, L)
        for name, f in fns.items():
            row = timed(lambda: f(cache), device, repeat, reset=lambda: cut_back(cache, L))
            out[name].append({"kv": L, **row})
        w = [out[k][-1]["wall_ms"] for k in fns]
        print(f"decode kv {L:4d}: wall model {w[0]:.2f}, lean {w[1]:.2f}, graph {w[2]:.2f} ms", flush=True)
    out["profile_graph_kv384"] = profile_graph(model, ex, ids, device)
    return out


@torch.no_grad()
def chunk_points(model, ids, device, repeat, new_list, past_list):
    rows = []
    for P in past_list:
        cache = filled_cache(model, ids, P)
        for n in new_list:
            if P + n > len(ids):
                continue
            piece = ids[None, P:P + n]
            for mode, keep in (("all_rows", 0), ("last_row", 1)):
                f = lambda: model(input_ids=piece, past_key_values=cache, use_cache=True, logits_to_keep=keep)
                row = timed(f, device, repeat, reset=lambda: cut_back(cache, P))
                rows.append({"new": n, "past": P, "mode": mode, **row})
            print(f"chunk new {n:3d} past {P:3d}: wall {rows[-2]['wall_ms']:.2f} / {rows[-1]['wall_ms']:.2f} ms", flush=True)
    return rows

def small_points(model, ids, device, repeat):
    vocab = model.config.vocab_size
    row = torch.randn(vocab, device=device).to(model.dtype)
    # .item() waits for the gpu, so the sleep trick makes no sense for these three
    out = {"argmax_item": timed(lambda: int(torch.argmax(row)), device, repeat * 5, gpu_time=False)}
    prompt = ids[:768].tolist()
    # the engine copies every new prompt to the gpu once, at admission
    out["prompt_to_device_768"] = timed(lambda: torch.tensor(prompt, dtype=torch.long, device=device), device,
                                        repeat * 5, gpu_time=False)
    out["new_cache"] = timed(lambda: new_cache(model), device, repeat * 5, gpu_time=False)
    return out


def driver_points(repeat):
    """Cost of the practice driver itself: an engine that does no work and commits one token
    per active request per step, with all requests released at time 0"""
    from bench.driver import run_replay

    class Null:
        def __init__(self):
            self.active = []

        def step(self, arrivals, emit):
            self.active += [[a["request_id"], a["output_tokens"]] for a in arrivals]
            for r in self.active[:8]:
                emit(r[0], 0)
                r[1] -= 1
            self.active = [r for r in self.active if r[1] > 0]

    out = {}
    for n_req in (1, 8):
        reqs = [{"request_id": f"r{i}", "arrival_ms": 0, "prompt_ids": [1], "output_tokens": 64} for i in range(n_req)]
        per_step = []
        for _ in range(repeat):
            res = run_replay(Null(), reqs, pressure=False)
            per_step.append((res["steps"][-1][1] - res["steps"][0][0]) / len(res["steps"]))
        out[f"{n_req}_commits_per_step"] = {"ms_per_step": round(statistics.median(per_step), 5)}
    # step cost = a + b * commits, from the two points
    a1, a8 = out["1_commits_per_step"]["ms_per_step"], out["8_commits_per_step"]["ms_per_step"]
    out["per_commit_ms"] = round((a8 - a1) / 7, 5)
    out["per_step_ms"] = round(a1 - out["per_commit_ms"], 5)
    return out


def profile_one(f, reset, device):
    from torch.profiler import ProfilerActivity, profile
    from torch.autograd import DeviceType
    try:
        #same forward without the profiler first: right after a profiler run the cpu side was about 2x slower on colab
        out = {"no_profiler": timed(f, device, 3, reset=reset)}
        # spread = kernels come at launch speed like a normal step, packed = behind a sleep, back to back
        for how in ("spread", "packed"):
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(3):
                    if how == "packed":
                        torch.cuda._sleep(SLEEP_CYCLES)
                    f()
                    sync(device)
                    reset()
            kern = [e for e in prof.events() if e.device_type == DeviceType.CUDA and "spin_kernel" not in e.name]
            by_name = {}
            for e in kern:
                by_name[e.name[:80]] = by_name.get(e.name[:80], 0.0) + e.device_time_total / 1000 / 3
            top = sorted(by_name.items(), key=lambda x: -x[1])[:8]
            out[how] = {"kernels_per_forward": len(kern) / 3,
                        "kernel_ms_per_forward": round(sum(by_name.values()), 4),
                        "top_kernels_ms": [[k, round(v, 4)] for k, v in top]}
        return out
    except Exception as e:  # the profiler is extra information, the table does not need it
        return {"error": f"{type(e).__name__}: {e}"[:300]}


def profile_kernels(model, ids, device):
    """Kernel count and summed kernel time of a few forwards, from torch.profiler (cuda only)"""
    if not device.startswith("cuda"):
        return "skipped, needs cuda"
    out = {}
    cases = {"decode_kv384": (384, 1), "chunk128_past0": (0, 128), "chunk128_past256": (256, 128),
             "chunk16_past256": (256, 16)}
    for name, (P, n) in cases.items():
        cache = filled_cache(model, ids, P)
        x = ids[None, P:P + n]
        f = lambda: model(input_ids=x, past_key_values=cache, use_cache=True)
        f()
        cut_back(cache, P)
        out[name] = profile_one(f, lambda: cut_back(cache, P), device)
    return out


def profile_graph(model, ex, ids, device):
    # the graph decode at kv 384. with graphs the profiler sees the kernels inside each replay too
    if not device.startswith("cuda"):
        return "skipped, needs cuda"
    cache = filled_cache(model, ids, 384)
    tok = int(ids[0])
    f = lambda: ex.decode(cache, tok)
    f()
    cut_back(cache, 384)
    return profile_one(f, lambda: cut_back(cache, 384), device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=TARGET)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--quick", action="store_true", help="fewer points, for cpu dry runs")
    ap.add_argument("--only-paths", action="store_true", help="only decode_paths, added to the table in --out")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out) if args.out else ROOT / "results" / "costs" / f"{where()}_costs.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.only_paths and not out.is_file():
        sys.exit(f"--only-paths adds to an existing table, {out} is not there")

    from transformers import AutoModelForCausalLM
    dtype = {"float16": torch.float16, "float32": torch.float32}[args.dtype]
    rev = TARGET_REVISION if args.model == TARGET else None
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=rev, dtype=dtype).to(args.device).eval()
    rng = random.Random(7)
    ids = torch.tensor([rng.randrange(min(model.config.vocab_size, 151643)) for _ in range(832)], device=args.device)

    kv = DECODE_KV[::3] if args.quick else DECODE_KV
    new = [1, 16, 128] if args.quick else CHUNK_NEW
    past = [0, 128] if args.quick else CHUNK_PAST
    from bench.run_practice import git_commit, gpu_state
    if args.only_paths:
        rec = json.loads(out.read_text())
        t0 = time.perf_counter()
        # its own record of when, where and on which commit, the rest of the table is older
        paths = {"time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "git_commit": git_commit(),
                 "libs": lib_versions(), "repeat": args.repeat, "gpu_state_start": gpu_state()}
        paths.update(decode_paths(model, ids, args.device, args.repeat, kv))
        paths["gpu_state_end"] = gpu_state()
        paths["run_s"] = round(time.perf_counter() - t0, 1)
        rec["decode_paths"] = paths
        out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
        print("added decode_paths to", out)
        return
    t0 = time.perf_counter()
    rec = {"place": where(), "time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
           "gpu": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "cpu",
           "cpu": platform.processor() or platform.machine(), "libs": lib_versions(),
           "model": args.model, "dtype": args.dtype, "repeat": args.repeat}
    rec["git_commit"] = git_commit()
    # clocks at three moments, the T4 lowers its sm clock when it gets hot or hits the 70 W cap
    rec["gpu_state"] = {"start": gpu_state()}
    rec["queue_depth"] = queue_depth(args.device)
    rec["decode"] = decode_points(model, ids, args.device, args.repeat, kv)
    rec["chunk"] = chunk_points(model, ids, args.device, args.repeat, new, past)
    rec["small"] = small_points(model, ids, args.device, args.repeat)
    rec["driver"] = driver_points(args.repeat)
    rec["decode_paths"] = decode_paths(model, ids, args.device, args.repeat, kv)
    rec["gpu_state"]["before_profiler"] = gpu_state()
    rec["kernels"] = profile_kernels(model, ids, args.device)
    rec["gpu_state"]["end"] = gpu_state()
    rec["run_s"] = round(time.perf_counter() - t0, 1)
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
